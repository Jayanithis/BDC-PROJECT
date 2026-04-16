package covid.stgcn

import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.functions._
import org.apache.spark.graphx.Edge
import org.apache.spark.rdd.RDD
import org.apache.spark.storage.StorageLevel
import breeze.linalg.DenseMatrix

object PredictSTGCN {
  def main(args: Array[String]): Unit = {
    val spark = SparkSession.builder()
      .appName("STGCN-Predict")
      .master("local[*]")
      .getOrCreate()

    import spark.implicits._

    val sc = spark.sparkContext
    val basePath = ".."

    // Load graph and data
    val edgesDF = spark.read.parquet(s"${basePath}/dataset/adjacency_edges")
    val edges = edgesDF.select("src", "dst", "weight").as[Edge[Double]].rdd.persist(StorageLevel.MEMORY_AND_DISK)

    val featuresDF = spark.read.parquet(s"${basePath}/dataset/node_features")
    val countriesDF = spark.read.parquet(s"${basePath}/dataset/countries")
    
    val numNodes = countriesDF.count().toInt
    val dates = featuresDF.select("date").distinct().orderBy(desc("date")).as[String].collect()
    
    println(s"Loaded: N=$numNodes nodes, T=${dates.length} time steps")

    // Load model weights
    val modelWeightsDF = spark.read.parquet(s"${basePath}/dataset/model_weights")
    val w1Array = modelWeightsDF.filter(col("key") === "w1").collect()(0).getAs[String]("value").split(",").map(_.toDouble)
    val w2Array = modelWeightsDF.filter(col("key") === "w2").collect()(0).getAs[String]("value").split(",").map(_.toDouble)
    
    val windowSize = 7
    val hiddenDim = 16
    val model = STGCN(STGCNModel.GCNLayer(windowSize, hiddenDim, w1Array), STGCNModel.GCNLayer(hiddenDim, 1, w2Array))
    
    // Last window input X [N, windowSize]
    val lastWindowDates = dates.slice(0, windowSize)
    val lastXDF = featuresDF.filter(col("date").isin(lastWindowDates: _*))
      .groupBy("node_id").pivot("date").agg(mean("confirmed").cast("double"))
    
    val lastXRDD = lastXDF.rdd.map(row => {
      val nodeId = row.getLong(0).toLong
      val feats = row.getValuesMap[Any](1).values.flatten.map(_.asInstanceOf[Double]).toArray.padTo(windowSize, 0.0)
      (nodeId, feats)
    }).persist(StorageLevel.MEMORY_AND_DISK)

    // Forward pass
    val predRDD = model.forward(lastXRDD, edges).mapValues(_.head).persist(StorageLevel.MEMORY_AND_DISK)
    
    // Save predictions Parquet + NumPy for Python viz
    val predDF = predRDD.toDF("node_id", "prediction")
      .join(countriesDF.select("node_id", "country"), Seq("node_id"))
      .coalesce(1)
    predDF.write.mode("overwrite").parquet(s"${basePath}/dataset/pred_output.parquet")
    
    // To npy compatible (sorted node_id)
    val predArray = predRDD.sortByKey().values.collect().map(p => p(0))
    import java.nio.file.{Files, Paths}
    import java.nio.ByteBuffer
    import java.nio.ByteOrder
    val npyHeader = s"""num\\u000Adescr: '|f8'<\\u000Adtype: '|f8'<\\u000Ashape: \\(${predArray.length}\\)\\u000A""".getBytes("UTF-8")
    
    val buffer = ByteBuffer.allocate(npyHeader.length + 8 * predArray.length).order(ByteOrder.LITTLE_ENDIAN)
    buffer.put(npyHeader)
    predArray.foreach(buffer.putDouble(_))
    
    Files.write(Paths.get(s"${basePath}/dataset/pred_output.npy"), buffer.array())
    
    println("✅ Prediction complete!")
    println(s"Saved pred_output.parquet (N=$numNodes next-day cases)")
    println(s"Saved pred_output.npy (NumPy compatible for plot_globe.py)")
    println("Sample preds: " + predArray.take(10).mkString(", "))

    spark.stop()
  }
}

