import spinal.core._
import spinal.lib._
import scala.language.postfixOps

case class CycleTransferCmdPort() extends Bundle {
  val address = UInt()
  val cycLen = CounterFlag()
  val cycPrd = CounterFlag()
  val cycCnt = CounterFlag()
}

object CycleTransferCmdPort{
  def apply(address: UInt, cycLenFlag: CounterFlag,
            cycPrdFlag: CounterFlag, cycCntFlag: CounterFlag): CycleTransferCmdPort = {
    val cycleTransferCmdPort = CycleTransferCmdPort()
    cycleTransferCmdPort.address := address
    cycleTransferCmdPort.cycLen := cycLenFlag
    cycleTransferCmdPort.cycPrd := cycPrdFlag
    cycleTransferCmdPort.cycCnt := cycCntFlag
    cycleTransferCmdPort
  }
}

object CycleTransferCmd{
  def apply(cycleStart: Int, cycleCount: Int, cycleLength: Int, cyclePeriod: Int): Stream[CycleTransferCmdPort] = {
    assert(cycleStart >= 0 && cycleCount >= 1 && cycleLength >= 1 && cyclePeriod >= 1)
    new CycleTransferCmd(cycleStart, cycleCount, cycleLength, cyclePeriod).io.rCmd
  }

  def apply(cycleRange: Range, cyclePeriod: Int): Stream[CycleTransferCmdPort] = {
    assert(cycleRange.start >= 0 && cycleRange.nonEmpty && cycleRange.step >= 1 && cyclePeriod >= 1)
    new CycleTransferCmd(cycleRange.start, cycleRange.length, cycleRange.step, cyclePeriod).io.rCmd
  }
}

/**
 * @param cycleStart The initial start address
 * @param cycleCount The cycle count for the whole range
 * @param cycleLength The length for each cycle
 * @param cyclePeriod The period for each cycle
 */
class CycleTransferCmd(val cycleStart: Int,
                       val cycleCount: Int,
                       val cycleLength: Int,
                       val cyclePeriod: Int) extends Component {

  require(cycleStart >= 0 && cycleCount >= 1 && cycleLength >= 1 && cyclePeriod >= 1)

  val io = new Bundle {
    val rCmd = master Stream CycleTransferCmdPort()
  }

  // (CycCnt, CycPrd, CycLen)
  val initCycLen = (0 to 1).map(_ % cycleLength)
  val initCycPrd = (0 to 1).map(_ % (cycleLength * cyclePeriod) / cycleLength)
  val initCycCnt = (0 to 1).map(_ % (cycleLength * cyclePeriod * cycleCount) / (cycleLength * cyclePeriod))
  val initCycBas = initCycCnt.map(_ * cycleLength + cycleStart)

  val initLastCycLen = initCycLen.map(_ == cycleLength - 1)
  val initLastCycPrd = initCycPrd.map(_ == cyclePeriod - 1)
  val initLastCycCnt = initCycCnt.map(_ == cycleCount - 1)

  val cycLen = UpCounter(cycleLength, io.rCmd.fire) init (initCycLen(1)) // Offset
  val cycPrd = UpCounter(cyclePeriod, cycLen.willOverflow) init (initCycPrd(1)) // Period
  val cycBas = StrideCounter(cycleStart, cycleStart + cycleCount * cycleLength - 1,
    cycleLength, cycPrd.willOverflow) init (initCycBas(1)) // Base
  val rAddr = RegInit(U(cycleStart, log2Up(cycleStart + cycleCount * cycleLength) bits)) // Result = Base + Offset

  when(cycLen.willEnable) {
    rAddr := cycBas.value + cycLen.value
  }

  io.rCmd.valid := True
  io.rCmd.address := rAddr
  // CycLen
  io.rCmd.cycLen.willEnable := True
  io.rCmd.cycLen.willOverflow := RegNextWhen(cycLen.willOverflowIfEna, cycLen.willEnable,
    Bool(initLastCycLen(0)))
  io.rCmd.cycLen.willNotOverflow := RegNextWhen(cycLen.willNotOverflowIfEna, cycLen.willEnable,
    Bool(!initLastCycLen(0)))
  io.rCmd.cycLen.willOverflowIfEna := RegNextWhen(cycLen.willOverflowIfEna, cycLen.willEnable,
    Bool(initLastCycLen(0)))
  io.rCmd.cycLen.willNotOverflowIfEna := RegNextWhen(cycLen.willNotOverflowIfEna, cycLen.willEnable,
    Bool(!initLastCycLen(0)))
  // CycPrd
  io.rCmd.cycPrd.willEnable := RegNextWhen(cycPrd.willEnable, cycLen.willEnable,
    Bool(initLastCycLen(0)))
  io.rCmd.cycPrd.willOverflow := RegNextWhen(cycPrd.willOverflow, cycLen.willEnable,
    Bool(initLastCycLen(0) && initLastCycPrd(0)))
  io.rCmd.cycPrd.willNotOverflow := RegNextWhen(cycPrd.willNotOverflow, cycLen.willEnable,
    Bool(initLastCycLen(0) && !initLastCycPrd(0)))
  io.rCmd.cycPrd.willOverflowIfEna := RegNextWhen(cycPrd.willOverflowIfEna, cycLen.willEnable,
    Bool(initLastCycLen(0) && initLastCycPrd(0)))
  io.rCmd.cycPrd.willNotOverflowIfEna := RegNextWhen(cycPrd.willNotOverflowIfEna, cycLen.willEnable,
    Bool(initLastCycLen(0) && !initLastCycPrd(0)))
  // CycCnt
  io.rCmd.cycCnt.willEnable := RegNextWhen(cycBas.willEnable, cycLen.willEnable,
    Bool(initLastCycLen(0) && initLastCycPrd(0)))
  io.rCmd.cycCnt.willOverflow := RegNextWhen(cycBas.willOverflow, cycLen.willEnable,
    Bool(initLastCycLen(0) && initLastCycPrd(0) && initLastCycCnt(0)))
  io.rCmd.cycCnt.willNotOverflow := RegNextWhen(cycBas.willNotOverflow, cycLen.willEnable,
    Bool(initLastCycLen(0) && initLastCycPrd(0) && !initLastCycCnt(0)))
  io.rCmd.cycCnt.willOverflowIfEna := RegNextWhen(cycBas.willOverflowIfEna, cycLen.willEnable,
    Bool(initLastCycLen(0) && initLastCycPrd(0) && initLastCycCnt(0)))
  io.rCmd.cycCnt.willNotOverflowIfEna := RegNextWhen(cycBas.willNotOverflowIfEna, cycLen.willEnable,
    Bool(initLastCycLen(0) && initLastCycPrd(0) && !initLastCycCnt(0)))
}