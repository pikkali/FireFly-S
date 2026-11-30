import spinal.core._
import spinal.core.internals._
import spinal.lib._

import scala.language.postfixOps

/**
 * Note that when the counter value is assigned by an external signal,
 * the willOverflowIfDec signal may be wrong.
 */
object DownCounter {
  def apply(start: BigInt, end: BigInt): DownCounter  = new DownCounter(start = start, end = end)
  def apply(range: Range): DownCounter = {
    require(range.step == 1)
    DownCounter(start = range.low, end = range.high)
  }
  def apply(stateCount: BigInt): DownCounter = new DownCounter(start = 0, end = stateCount - 1)
  def apply(bitCount: BitCount): DownCounter = new DownCounter(start = 0, end = (BigInt(1) << bitCount.value) - 1)

  def apply(start: BigInt, end: BigInt, dec: Bool) : DownCounter  = {
    val downCounter = DownCounter(start, end)
    when (dec) {
      downCounter.enable()
    }
    downCounter
  }
  def apply(range: Range, dec: Bool): DownCounter  = {
    require(range.step == 1)
    DownCounter(start = range.low, end = range.high, dec = dec)
  }
  def apply(stateCount: BigInt, dec: Bool): DownCounter = DownCounter(start = 0, end = stateCount - 1, dec = dec)
  def apply(bitCount: BitCount, dec: Bool): DownCounter = DownCounter(start = 0, end = (BigInt(1) << bitCount.value) - 1,dec = dec)
}

// start and end inclusive, down Counter
class DownCounter(val start: BigInt, val end: BigInt) extends ImplicitArea[UInt] {
  require(start <= end)
  val willEnable = False.allowOverride
  val willClearIfEna = False.allowOverride

  def enable(): Unit = willEnable := True
  def clearIfEna(): Unit = willClearIfEna := True

  val valueNext = UInt(log2Up(end + 1) bit)
  val value = RegNextWhen(valueNext, willEnable) init(end)

  val willOverflowIfDec = if (end == start) True else RegNextWhen(value === start + 1 & !willClearIfEna, willEnable, False)
  val willNotOverflowIfDec = if (end == start) False else RegNextWhen(value =/= start + 1 | willClearIfEna, willEnable, True)

  val willClear = willClearIfEna & willEnable
  val willOverflow = willOverflowIfDec && willEnable
  val willNotOverflow = willNotOverflowIfDec && willEnable
  val willReset = (willClearIfEna | willOverflowIfDec) & willEnable

  if (isPow2(end + 1) && start == 0) {   //Check if using overflow follow the spec
    valueNext := Mux(willClear, U(end), value - willEnable.asUInt).resized
  } else {
    valueNext := Mux(willClear | willOverflowIfDec, U(end), value - willEnable.asUInt).resized
  }

  willOverflowIfDec.allowPruning()
  willNotOverflowIfDec.allowPruning()
  willOverflow.allowPruning()
  willNotOverflow.allowPruning()

  override def implicitValue: UInt = this.value

  /**
   * Convert this stream to a flow. It will send each value only once. It is "start declusive, end exclusive". 
   * This means that the current value will only be sent if the DownCounter decrements.
   */
  def toFlow(): Flow[UInt] = {
    val flow = Flow(value)
    flow.payload := value
    flow.valid := willEnable
    flow
  }

  def init(initValue : BigInt): this.type ={
    value.removeInitAssignments()
    value.init(initValue)
    if (willOverflowIfDec.isReg) {
      willOverflowIfDec.init(Bool(initValue == start))
      willNotOverflowIfDec.init(Bool(initValue != start))
    }
    this
  }
}