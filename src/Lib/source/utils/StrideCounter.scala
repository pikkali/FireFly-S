import spinal.core._
import spinal.lib._

import scala.annotation.tailrec
import scala.language.postfixOps

/**
 * Note that when the counter value is assigned by an external signal,
 * the willOverflowIfena signal may be wrong.
 */
object StrideCounter {
  def apply(start: BigInt, end: BigInt, stride: BigInt) : StrideCounter =
    new StrideCounter(start, end, stride)
  def apply(range: Range): StrideCounter = {
    StrideCounter(start = range.low, end = range.high, stride = range.step)
  }
  def apply(stateCount: BigInt, stride: BigInt): StrideCounter =
    new StrideCounter(0, stateCount - 1, stride)
  def apply(bitCount: BitCount, stride: BigInt): StrideCounter =
    new StrideCounter(0, (BigInt(1) << bitCount.value) - 1, stride)
  def apply(start: BigInt, end: BigInt, stride: BigInt, ena: Bool) : StrideCounter = {
    val strideCounter = StrideCounter(start,end, stride)
    when(ena) {
      strideCounter.enable()
    }
    strideCounter
  }
  def apply(range : Range, ena: Bool) : StrideCounter = {
    StrideCounter(start = range.low, end = range.high, stride = range.step, ena = ena)
  }
  def apply(stateCount: BigInt, stride: BigInt, ena: Bool): StrideCounter =
    StrideCounter(0, stateCount-1, stride, ena)
  def apply(bitCount: BitCount, stride: BigInt, ena: Bool): StrideCounter =
    StrideCounter(0, (BigInt(1)<<bitCount.value)-1, stride, ena)
}

// start and end enalusive, stride Counter
class StrideCounter(val start: BigInt, val end: BigInt, val stride: BigInt) extends ImplicitArea[UInt] {
  require(stride > 0)
  val willEnable = False.allowOverride
  val willClearIfEna = False.allowOverride

  def enable(): Unit = willEnable := True
  def clearIfEna(): Unit = willClearIfEna := True

  val valueNext = UInt(log2Up(end + 1) bit)
  val value = RegNextWhen(valueNext, willEnable) init(start)

  // end = 7, start = 0, stride = 4 -> 0, 4, 0, 4
  // (end - start) / stride = 1
  val twinEnd = (end - start) / stride
  val twinValueNext = UInt(log2Up(twinEnd + 1) bit)
  val twinValue = RegNextWhen(twinValueNext, willEnable) init(0)

  val willOverflowIfEna = if (twinEnd == 0) True else RegNextWhen(twinValue === twinEnd - 1 & !willClearIfEna, willEnable, False)
  val willNotOverflowIfEna = if (twinEnd == 0) False else RegNextWhen(twinValue =/= twinEnd - 1 | willClearIfEna, willEnable, True)

  val willClear = willClearIfEna & willEnable
  val willOverflow = willOverflowIfEna && willEnable
  val willNotOverflow = willNotOverflowIfEna && willEnable
  val willReset = (willClearIfEna | willOverflowIfEna) & willEnable

  if (isPow2(twinEnd + 1)) {
    twinValueNext := Mux(willClearIfEna, U(0), twinValue + willEnable.asUInt).resized
  } else {
    twinValueNext := Mux(willOverflowIfEna | willClearIfEna, U(0), twinValue + willEnable.asUInt).resized
  }

  if (isPow2(end + 1) && start == 0) {
    valueNext := Mux(willClearIfEna, U(start), value + stride).resized
  } else {
    valueNext := Mux(willOverflowIfEna | willClearIfEna, U(start), value + stride).resized
  }

  willOverflowIfEna.allowPruning()
  willNotOverflowIfEna.allowPruning()
  willOverflow.allowPruning()
  willNotOverflow.allowPruning()

  override def implicitValue: UInt = this.value

  /**
   * Convert this stream to a flow. It will send each value only once. It is "start declusive, end exclusive". 
   * This means that the current value will only be sent if the StrideCounter enables.
   */
  def toFlow: Flow[UInt] = {
    val flow = Flow(value)
    flow.payload := value
    flow.valid := willEnable
    flow
  }

  def init(initValue : BigInt): this.type = {
    value.removeInitAssignments()
    twinValue.removeInitAssignments()
    value.init(initValue)
    twinValue.init((initValue - start) / stride)
    if (willOverflowIfEna.isReg) {
      willOverflowIfEna.init(Bool((initValue - start) / stride == (end - start) / stride))
      willNotOverflowIfEna.init(Bool((initValue - start) / stride != (end - start) / stride))
    }
    this
  }
}