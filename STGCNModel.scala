package covid.stgcn

import org.apache.spark.graphx._
import org.apache.spark.rdd.RDD
import org.apache.spark.sql.SparkSession
import org.apache.spark.SparkContext
import org.apache.spark.storage.StorageLevel

case class GCNLayer(inDim: Int, outDim: Int, weight: Array[Double]) {
  // Broadcast weight matrix for RDD efficiency
  val wBroadcast = SparkSession.getActiveSession.get.sparkContext.broadcast(weight)
  
  def compute(features: RDD[(VertexId, Array[Double])], 
              edges: RDD[Edge[Double]]): RDD[(VertexId, Array[Double])] = {
    
    // Build graph
    val graph = Graph.fromEdges(edges, 0.0)
    
    // Send source features weighted by edge weight
    val sendMsg = (triplet: EdgeContext[Array[Double], Double, Array[Double]]) => {
      val weightedFeat = new Array[Double](inDim)
      var j = 0
      while (j < inDim) {
        weightedFeat(j) = triplet.srcAttr(j) * triplet.attr // edge weight
        j += 1
      }
      triplet.sendToDst(weightedFeat)
    }
    
    // Merge: sum incoming weighted neighbors, normalize by degree
    val mergeMsg = (msgs: Iterator[Array[Double]]): Array[Double] => {
      val summed = new Array[Double](inDim)
      var count = 0
      msgs.foreach { msg =>
        var j = 0
        while (j < inDim) {
          summed(j) += msg(j)
          j += 1
        }
        count += 1
      }
      
      val normFeats = new Array[Double](inDim)
      val degreeNorm = if (count > 0) 1.0 / count else 1.0 // mean pooling approx
      var j = 0
      while (j < inDim) {
        normFeats(j) = summed(j) * degreeNorm
        j += 1
      }
      normFeats
    }
    
    // Propagate + self-loop + linear transform W + ReLU
    val propOut = graph.aggregateMessages(sendMsg, mergeMsg).persist(StorageLevel.MEMORY_AND_DISK)
    
    // Add self features + matmul W row-wise (reshape weight flat row-major)
    val out = features.fullOuterJoin(propOut)
      .mapValues {
        case (selfFeat, Some(neigh)) => 
          // self + neigh
          val combined = new Array[Double](inDim)
          var j = 0
          while (j < inDim) {
            combined(j) = (selfFeat(j) + neigh(j)) / 2.0 // D^-1/2 A D^-1/2 approx
            j += 1
          }
          // Matmul: feat * W[inDim x outDim]
          val w = wBroadcast.value
          val featOut = new Array[Double](outDim)
          var i = 0
          while (i < outDim) {
            var k = 0
            var sum = 0.0
            while (k < inDim) {
              sum += combined(k) * w(k * outDim + i)
              k += 1
            }
            featOut(i) = math.max(0.0, sum) // ReLU
            i += 1
          }
          featOut
        case (selfFeat, None) => 
          // Isolated: self * W
          val w = wBroadcast.value
          val featOut = new Array[Double](outDim)
          var i = 0
          while (i < outDim) {
            var k = 0
            var sum = 0.0
            while (k < inDim) {
              sum += selfFeat(k) * w(k * outDim + i)
              k += 1
            }
            featOut(i) = math.max(0.0, sum)
            i += 1
          }
          featOut
      }.persist(StorageLevel.MEMORY_AND_DISK)
    
    out
  }
}

case class STGCN(gcn1: GCNLayer, gcn2: GCNLayer) {
  def forward(features: RDD[(VertexId, Array[Double])], 
              edges: RDD[Edge[Double]]): RDD[(VertexId, Array[Double])] = {
    val h1 = gcn1.compute(features, edges)
    gcn2.compute(h1, edges)
  }
}

object STGCNModel {
  def apply(numNodes: Int, inChannels: Int, hiddenChannels: Int, outChannels: Int): STGCN = {
    val w1 = new Array[Double](inChannels * hiddenChannels)
    val w2 = new Array[Double](hiddenChannels * outChannels)
    // Xavier init
    val limit1 = math.sqrt(6.0f / (inChannels.toFloat + hiddenChannels))
    val limit2 = math.sqrt(6.0f / (hiddenChannels.toFloat + outChannels))
    var i = 0
    while (i < w1.length) {
      w1(i) = (math.random() * 2 - 1) * limit1
      i += 1
    }
    i = 0
    while (i < w2.length) {
      w2(i) = (math.random() * 2 - 1) * limit2
      i += 1
    }
    STGCN(GCNLayer(inChannels, hiddenChannels, w1), GCNLayer(hiddenChannels, outChannels, w2))
  }
}

