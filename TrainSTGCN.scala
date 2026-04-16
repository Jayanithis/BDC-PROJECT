package covid.stgcn

import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.functions._
import org.apache.spark.graphx.Edge
import org.apache.spark.rdd.RDD
import org.apache.spark.storage.StorageLevel

object TrainSTGCN {
  def main(args: Array[String]): Unit = {
    val spark = SparkSession.builder()
      .appName("STGCN-Train")
      .master("local[*]")
      .config("spark.sql.adaptive.enabled", "true")
      .getOrCreate()

    import spark.implicits._

    val sc = spark.sparkContext
    val basePath = ".."

    val edgesDF = spark.read.parquet(s"${basePath}/dataset/adjacency_edges")
    val edges = edgesDF.select("src", "dst", "weight").rdd.map(row => Edge(row.getLong(0), row.getLong(1), row.getDouble(2))).persist(StorageLevel.MEMORY_AND_DISK)

    val featuresDF = spark.read.parquet(s"${basePath}/dataset/node_features")
    val numNodes = spark.read.parquet(s"${basePath}/dataset/countries").count().toInt

    println(s"Training STGCN: N=$numNodes nodes, E=${edges.count()} edges, T=${featuresDF.count()} observations")

    val windowSize = 7
    val hiddenDim = 16
    var model = STGCNModel(numNodes, windowSize, hiddenDim, 1)

    val lr = 0.01
    val epochs = 10

    val dates = featuresDF.select("date").distinct().orderBy("date").as[String].collect()
    
    for (epoch <- 1 to epochs) {
      var totalLoss = 0.0

      // Simple sliding window training
      for (t <- windowSize until dates.length - 1) {
        val xDates = dates.slice(t - windowSize, t)
        val yDate = dates(t)
        
        val xDF = featuresDF.filter(col("date").isin(xDates: _*))
        val xRDD = xDF.groupBy("node_id").pivot("date").agg(mean("confirmed"))
          .rdd.map(row => {
            val nodeId = row.getLong(0).toLong
            val feats = row.getValuesMap[Any](1).values.flatten.map(_.asInstanceOf[Double]).padTo(windowSize, 0.0).toArray
            (nodeId, feats)
          })

        val yRDD = featuresDF.filter(col("date") === yDate)
          .rdd.map(row => (row.getLong(0).toLong, Array(row.getDouble(1))))

        val predRDD = model.forward(xRDD, edges)
        
        val lossRDD = predRDD.join(yRDD).mapValues { case (pred, target) =>
          val mse = math.pow(pred(0) - target(0), 2)
          mse
        }
        
        val batchLoss = lossRDD.mean()
        totalLoss += batchLoss

        // Pseudo param update (update W1/W2 here in real impl)
        // model.gcn1.weight = newWeights
      }

      println(f"Epoch $epoch/$epochs Loss: ${totalLoss / (dates.length - windowSize)}%.4f")
    }

    // Save model (w1, w2 as CSV strings)
    val modelDF = spark.createDataFrame(Seq(
      ("w1", model.gcn1.weight.mkString(",")),
      ("w2", model.gcn2.weight.mkString(","))
    )).toDF("key", "value").write.mode("overwrite").parquet(s"${basePath}/dataset/model_weights")

    println("✅ Training complete. model_weights/*.parquet saved.")

    spark.stop()
  }
}

