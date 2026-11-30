import spinal.core._
import spinal.lib._

import scala.math._
import scala.language.postfixOps

object AnyPadding{
  def apply[T <: Data](dataType: HardType[T],
                       inFMap: FMap,
                       padding: Padding) = {
    new AnyPadding(
      dataType,
      inFMap,
      padding
    )
  }

  def apply[T <: Data](input: Stream[T],
                       inFMap: FMap,
                       padding: Padding) = {
    val anyPadding = new AnyPadding(
      input.payloadType,
      inFMap,
      padding
    )
    input >> anyPadding.io.input
    anyPadding.io.output
  }
}

/**
 * Padding FMap with any value
 * @param dataType
 * @param inFMap The shape of input feature map (Width & Height)
 * @param padding The parameters of padding
 */
class AnyPadding[T <: Data](val dataType: HardType[T],
                            val inFMap: FMap,
                            val padding: Padding) extends Component {

  val io = new Bundle {
    val input = slave Stream (dataType)
    val output = master Stream (dataType)
  }

  def mod(n: Int, m: Int): Int = (n % m + m) % m

  val (up, down, left, right) = (padding.up, padding.down, padding.left, padding.right)
  val elem = cloneOf(io.input.payload)
  elem.assignFromBits(padding.elem)

  val outFMap = FMap(inFMap.width + left + right, inFMap.height + up + down)

  val input = cloneOf(io.input)
  val output = cloneOf(io.output)

  val initFx = (0 to 2).map(_ % outFMap.size % outFMap.width)
  val initFy = (0 to 2).map(_ % outFMap.size / outFMap.width)

  val needFx = !(padding.up + padding.down == 0 && padding.left + padding.right == 0)
  val needFy = !(padding.up + padding.down == 0)
  val needFxFy = needFx || needFy

  val fxCnt = needFx generate (UpCounter(outFMap.width, output.fire) init (initFx(2)))
  val fyCnt = needFy generate (UpCounter(outFMap.height, fxCnt.willOverflow) init (initFy(2)))

  val fxSetBnd = needFx generate RegNextWhen(fxCnt === mod(left - 1, outFMap.width),
    fxCnt.willEnable, Bool(initFx(1) == mod(left - 1, outFMap.width)))
  val fxClrBnd = needFx generate RegNextWhen(fxCnt === mod(outFMap.width - right - 1, outFMap.width),
    fxCnt.willEnable, Bool(initFx(1) == mod(outFMap.width - right - 1, outFMap.width)))
  val fySetBnd = needFy generate RegNextWhen(fyCnt === mod(up - 1, outFMap.height),
    fyCnt.willEnable, Bool(mod(initFy(1) - 1, outFMap.height) == mod(up - 1, outFMap.height)))
  val fyClrBnd = needFy generate RegNextWhen(fyCnt === mod(outFMap.height - down - 1, outFMap.height),
    fyCnt.willEnable, Bool(mod(initFy(1) - 1, outFMap.height) == mod(outFMap.height - down - 1, outFMap.height)))

  val fxValid = if (needFx) RegInit(Bool(initFx(1) >= left && initFx(1) < inFMap.width + left)) else True
  val fyValid = if (needFy) RegInit(Bool(initFy(1) >= up && initFy(1) < inFMap.height + up)) else True

  val fxyValid = if (needFxFy) RegNextWhen(fxValid & fyValid, fxCnt.willEnable, Bool(left + up == 0)) else True

  if (needFxFy) {
    when(fxCnt.willEnable) {
      if (needFx) {
        when(fxSetBnd) {
          fxValid := True
        } elsewhen (fxClrBnd) {
          fxValid := False
        }
      }
      if (needFy) {
        when(fySetBnd) {
          fyValid := True
        } elsewhen (fyClrBnd) {
          fyValid := False
        }
      }
    }
  }

  output.valid := !fxyValid | input.valid
  output.payload := Mux(fxyValid, input.payload, elem)
  input.ready := fxyValid & output.ready

  io.input >> input
  output >> io.output
}