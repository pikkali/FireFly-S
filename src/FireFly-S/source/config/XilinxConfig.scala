import spinal.core._
import scala.math._
import SparseNNUtils._

case class BRAM(bitWidth: Int, depth: Int,
                num: Int = 1, series: Int = 1, parallel: Int = 1) {
  require(bitWidth > 0 && depth > 0 && num > 0 &&
    series > 0 && series > 0, "BRAM parameters must be greater than 0")
  val depthWidth = max(1, log2Up(depth))
  val bitCount = bitWidth * depth * num
}

object BRAM {
  val presets = Seq(
    BRAM(bitWidth = 1, depth = 16384),
    BRAM(bitWidth = 2, depth = 8192),
    BRAM(bitWidth = 4, depth = 4096),
    BRAM(bitWidth = 9, depth = 2048),
    BRAM(bitWidth = 18, depth = 1024)
  )

  def resources(bitWidth: Int, depth: Int): BRAM = {
    val series = presets.map(ram => ceil(max(1, depth.toDouble / ram.depth)).toInt)
    val parallel = presets.map(ram => ceil(max(1, bitWidth.toDouble / ram.bitWidth)).toInt)
    val result = (series zip parallel).map { case (s, p) => s * p }

    BRAM(bitWidth = presets(result.indexOf(result.min)).bitWidth,
      depth = presets(result.indexOf(result.min)).depth,
      num = result.min,
      series = series(result.indexOf(result.min)),
      parallel = parallel(result.indexOf(result.min))
    )
  }

  def resources(data: Seq[Int]): BRAM = {
    val bitWidth = data.map(howManyBits).max
    val depth = data.length
    resources(bitWidth, depth)
  }

}
