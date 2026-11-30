import spinal.core._
import spinal.lib._

import scala.language.postfixOps

/**
 * Note that when the counter value is assigned by an external signal,
 * the willOverflowIfEna signal may be wrong.
 */
object UpCounter {
  def apply(start: BigInt, end: BigInt): UpCounter = new UpCounter(start = start, end = end)
  def apply(range: Range): UpCounter = {
    require(range.step == 1)
    UpCounter(start = range.low, end = range.high)
  }
  def apply(stateCount: BigInt): UpCounter = new UpCounter(start = 0, end = stateCount-1)
  def apply(bitCount: BitCount): UpCounter = new UpCounter(start = 0, end = (BigInt(1) << bitCount.value)-  1)

  def apply(start: BigInt, end: BigInt, ena: Bool): UpCounter = {
    val upCounter = UpCounter(start,end)
    when (ena) {
      upCounter.enable() }
    upCounter
  }
  def apply(range: Range, ena: Bool) : UpCounter = {
    require(range.step == 1)
    UpCounter(start = range.low, end = range.high, ena = ena)
  }
  def apply(stateCount: BigInt, ena: Bool): UpCounter = UpCounter(start = 0, end = stateCount - 1, ena = ena)
  def apply(bitCount: BitCount, ena: Bool): UpCounter = UpCounter(start = 0, end = (BigInt(1) << bitCount.value) - 1, ena = ena)
}

// start and end inclusive, Up Counter
class UpCounter(val start: BigInt, val end: BigInt) extends ImplicitArea[UInt] {
  require(start <= end)
  val willEnable = False.allowOverride
  val willClearIfEna = False.allowOverride

  def enable(): Unit = willEnable := True
  def clearIfEna(): Unit = willClearIfEna := True

  val valueNext = UInt(log2Up(end + 1) bit)
  val value = RegNextWhen(valueNext, willEnable) init(start)

  val willOverflowIfEna = if (end == start) True else RegNextWhen(value === end - 1 & !willClearIfEna, willEnable, False)
  val willNotOverflowIfEna = if (end == start) False else RegNextWhen(value =/= end - 1 | willClearIfEna, willEnable, True)

  val willClear = willClearIfEna & willEnable
  val willOverflow = willOverflowIfEna && willEnable
  val willNotOverflow = willNotOverflowIfEna && willEnable
  val willReset = (willClearIfEna | willOverflowIfEna) & willEnable

  if (isPow2(end + 1) && start == 0) {  //Check if using overflow follow the spec
    valueNext := Mux(willClearIfEna, U(start), value + willEnable.asUInt).resized
  } else {
    valueNext := Mux(willOverflowIfEna | willClearIfEna, U(start), value + willEnable.asUInt).resized
  }

  willOverflowIfEna.allowPruning()
  willNotOverflowIfEna.allowPruning()
  willOverflow.allowPruning()
  willNotOverflow.allowPruning()

  override def implicitValue: UInt = this.value

  /**
   * Convert this stream to a flow. It will send each value only once. It is "start declusive, end exclusive".
   * This means that the current value will only be sent if the UpCounter increments.
   */
  def toFlow: Flow[UInt] = {
    val flow = Flow(value)
    flow.payload := value
    flow.valid := willEnable
    flow
  }

  def init(initValue : BigInt): this.type = {
    value.removeInitAssignments()
    value.init(initValue)
    if (willOverflowIfEna.isReg) {
      willOverflowIfEna.init(Bool(initValue == end))
      willNotOverflowIfEna.init(Bool(initValue != end))
    }
    this
  }
}