package covid.stgcn

import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.functions._
import org.apache.spark.sql.types._
import org.apache.spark.sql.expressions.Window
import org.apache.spark.sql.functions.udf

object PreprocessApp {
  def main(args: Array[String]): Unit = {
    val spark = SparkSession.builder()
      .appName("COVID-STGCN-Preprocess")
      .master("local[*]")
      .config("spark.sql.adaptive.enabled", "true")
      .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
      .getOrCreate()

    import spark.implicits._

    val basePath = ".."
    
    // Load time series data
    val confPath = s"${basePath}/time_series_covid19_confirmed_global.csv"
    val confDF = spark.read.option("header", "true").csv(confPath)
    
    // Extract unique countries with lat/lon (first non-null)
    val countriesDF = confDF.groupBy("Country/Region")
      .agg(
        first("Lat").as("Lat"),
        first("Long").as("Long")
      ).withColumnRenamed("Country/Region", "country")

    // Consistent node_id 0..N-1
    val windowSpec = Window.orderBy("country")
    val nodeIndex = countriesDF.withColumn("node_id", row_number().over(windowSpec) - 1)
    
    // Melt date columns to long format
    val dateCols = confDF.columns.filter(_.matches("\\d{1,4}-\\d{1,2}-\\d{1,2}"))
    
    var meltedConf = spark.emptyDataFrame
    for (dateCol <- dateCols) {
      val tempDF = confDF.select(
        col("Country/Region").as("country"),
        lit(dateCol).as("date"),
        col(dateCol).cast("double").as("confirmed")
      )
      meltedConf = if (meltedConf.isEmpty) tempDF else meltedConf.union(tempDF)
    }
    
    meltedConf = meltedConf.groupBy("country", "date")
      .agg(sum("confirmed").as("confirmed"))
      .withColumn("date", to_date(col("date"), "yyyy-MM-dd"))
      .filter(col("confirmed").isNotNull)
    
    // Join node_id
    val featuresDF = meltedConf.join(nodeIndex.select("country", "node_id"), Seq("country"))
      .filter(col("node_id").isNotNull)
    
    // Haversine distance UDF for adjacency
    val haversineUDF = udf((lat1: Double, lon1: Double, lat2: Double, lon2: Double) => {
      val r = 6371.0
      val dLat = math.toRadians(lat2 - lat1)
      val dLon = math.toRadians(lon2 - lon1)
      val a = math.sin(dLat / 2) * math.sin(dLat / 2) +
        math.cos(math.toRadians(lat1)) * math.cos(math.toRadians(lat2)) *
        math.sin(dLon / 2) * math.sin(dLon / 2)
      val c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
      r * c
    })
    
    // Cartesian pairs for edges
    val cartesian = nodeIndex.alias("c1").crossJoin(nodeIndex.alias("c2"))
      .filter(col("c1.country") < col("c2.country"))
      .withColumn("dist_km", haversineUDF(
        col("c1.Lat"), col("c1.Long"), col("c2.Lat"), col("c2.Long")))
      .filter(col("dist_km") < 5000.0)
      .select(
        col("c1.node_id").cast("long").as("src"),
        col("c2.node_id").cast("long").as("dst"),
        col("dist_km"),
        (lit(1.0) / (lit(1.0) + col("dist_km") / lit(1000.0))).as("weight")
      ).coalesce(1)
    
    // Create dataset dir if missing (Spark auto)
    
    // Save
    cartesian.write.mode("overwrite").parquet(s"${basePath}/dataset/adjacency_edges")
    featuresDF.write.mode("overwrite").partitionBy("date").parquet(s"${basePath}/dataset/node_features")
    nodeIndex.select("country", "Lat", "Long", "node_id").coalesce(1).write.mode("overwrite").parquet(s"${basePath}/dataset/countries")
    
    val numNodes = nodeIndex.count()
    val numEdges = cartesian.count()
    val numDates = featuresDF.select("date").distinct().count()
    
    println(s"✅ Preprocessing complete!")
    println(s"  Nodes: $numNodes")
    println(s"  Edges: $numEdges")
    println(s"  Dates: $numDates")
    
    spark.stop()
  }
}

