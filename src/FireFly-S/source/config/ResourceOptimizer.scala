import scala.math._
import scala.util.Random

object ResourceOptimizer {

  def isPowerOfTwo(n: Int): Boolean = (n != 0) && (n & (n - 1)) == 0

  def minResourceUsageWithPlan(bitWidth: Int, depthList: Seq[Int], maxGroupSize: Int,
                               isPow2: Boolean = false): (Int, Seq[Int], Seq[Seq[Int]]) = {
    val n = depthList.length
    val dp = Array.fill(n + 1)(Int.MaxValue)
    val plan = Array.fill(n + 1)(-1)
    dp(0) = 0

    for (i <- 1 to n) {
      for (k <- 1 to min(i, maxGroupSize)) {
        // Skip if isPow2 is true and k is not a power of two
        if (!isPow2 || isPowerOfTwo(k)) {
          val bram = BRAM.resources(bitWidth, depthList.slice(i - k, i).sum)
          if (dp(i) > dp(i - k) + bram.num) {
            dp(i) = dp(i - k) + bram.num
            plan(i) = k
          }
        }
      }
    }

    // Backtrack to find the merge plan
    var mergeNum = Seq.empty[Int]
    var mergePlan = Seq.empty[Seq[Int]]
    var i = n
    while (i > 0) {
      val k = plan(i)
      mergeNum = k +: mergeNum
      mergePlan = depthList.slice(i - k, i) +: mergePlan
      i -= k
    }

    (dp(n), mergeNum, mergePlan)
  }

  def main(args: Array[String]): Unit = {
    // // println(s"Merge plan: ${System.lineSeparator() ++ SparseNNUtils.seq2Str(mergePlan)}")
    // SparseNNUtils.printSeq(mergePlan)
    // SparseNNUtils.printSeq(SparseNNUtils.expandSeq(mergePlan, Seq(6, 6), 0))
    // SparseNNUtils.printSeq(SparseNNUtils.expandSeq(Seq(Seq(Seq(1, 2), Seq(3)), Seq(4, 5), Seq(Seq(6,8), Seq(7))), Seq(3, 3, 3), 0))

  }
}
