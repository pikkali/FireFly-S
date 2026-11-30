import spinal.core._
import spinal.core.sim._
import spinal.lib._
import spinal.lib.sim._
import SparseNNUtils._

import java.io.{BufferedInputStream, File, FileInputStream, FileOutputStream}
import java.util.zip.GZIPInputStream
import scala.language.postfixOps
import scala.util.Random

/**
 * Shared Verilator simulation harness and golden software reference for FireFly-S models.
 */
object FireFlySSimRunner {

  case class LayerSpec(
      kh: Int,
      kw: Int,
      ci: Int,
      co: Int,
      isLinear: Boolean = false,
      padding: Option[Padding] = None,
      pooling: Pooling = Pooling(1, 1),
      stride: Int = 1,
      outVMemWidth: Int = 11
  )

  case class CliOptions(
      batch: Int = 8,
      seed: Int = 8,
      paramDir: Option[String] = None,
      paramArchive: Option[String] = None,
      synthetic: Boolean = false,
      weightSparsity: Double = 0.90,
      inputFireRate: Double = 0.15,
      freqMHz: Double = 1000.0 / 3.0,
      emitVerilog: Option[String] = None
  )

  def parseArgs(
      args: Array[String],
      defaultBatch: Int = 8,
      defaultParamArchive: Option[String] = None,
      defaultWeightSparsity: Double = 0.90,
      defaultFireRate: Double = 0.15
  ): CliOptions = {
    var opts = CliOptions(
      batch = defaultBatch,
      paramArchive = defaultParamArchive,
      weightSparsity = defaultWeightSparsity,
      inputFireRate = defaultFireRate
    )
    var i = 0
    while (i < args.length) {
      args(i) match {
        case "--batch" if i + 1 < args.length =>
          opts = opts.copy(batch = args(i + 1).toInt); i += 2
        case "--seed" if i + 1 < args.length =>
          opts = opts.copy(seed = args(i + 1).toInt); i += 2
        case "--param-dir" if i + 1 < args.length =>
          opts = opts.copy(paramDir = Some(args(i + 1)), synthetic = false); i += 2
        case "--synthetic" =>
          opts = opts.copy(synthetic = true); i += 1
        case "--weight-sparsity" if i + 1 < args.length =>
          opts = opts.copy(weightSparsity = args(i + 1).toDouble); i += 2
        case "--fire-rate" if i + 1 < args.length =>
          opts = opts.copy(inputFireRate = args(i + 1).toDouble); i += 2
        case "--freq-mhz" if i + 1 < args.length =>
          opts = opts.copy(freqMHz = args(i + 1).toDouble); i += 2
        case "--emit-verilog" if i + 1 < args.length =>
          opts = opts.copy(emitVerilog = Some(args(i + 1))); i += 2
        case other =>
          throw new IllegalArgumentException(s"Unknown argument: $other")
      }
    }
    opts
  }

  /** Extract a POSIX .tar.gz parameter archive using only JDK standard library streams. */
  private def extractTarGz(archivePath: String, destDir: File): File = {
    destDir.mkdirs()
    val gis = new GZIPInputStream(new BufferedInputStream(new FileInputStream(archivePath)))
    try {
      val header = new Array[Byte](512)
      val buf    = new Array[Byte](8192)
      def readFully(dst: Array[Byte], len: Int): Boolean = {
        var off = 0
        while (off < len) {
          val n = gis.read(dst, off, len - off)
          if (n < 0) return false
          off += n
        }
        true
      }
      var done = false
      while (!done && readFully(header, 512)) {
        if (header.forall(_ == 0)) {
          done = true
        } else {
          val name = new String(header, 0, 100, "US-ASCII").takeWhile(_ != 0).trim
          val sizeStr = new String(header, 124, 12, "US-ASCII").takeWhile(c => c != 0 && c != ' ').trim
          val fileSize = if (sizeStr.isEmpty) 0L else java.lang.Long.parseLong(sizeStr, 8)
          val typeFlag = header(156).toChar
          if ((typeFlag == '0' || typeFlag == 0) && name.nonEmpty) {
            val outFile = new File(destDir, new File(name).getName)
            val fos = new FileOutputStream(outFile)
            try {
              var remaining = fileSize
              while (remaining > 0) {
                val toRead = scala.math.min(buf.length.toLong, remaining).toInt
                val n = gis.read(buf, 0, toRead)
                if (n < 0) throw new IllegalStateException(s"Unexpected EOF extracting $archivePath")
                fos.write(buf, 0, n)
                remaining -= n
              }
            } finally {
              fos.close()
            }
          } else {
            var remaining = fileSize
            while (remaining > 0) {
              val n = gis.read(buf, 0, scala.math.min(buf.length.toLong, remaining).toInt)
              if (n < 0) remaining = 0 else remaining -= n
            }
          }
          val pad = ((512L - (fileSize % 512L)) % 512L).toInt
          if (pad > 0) readFully(header, pad)
        }
      }
    } finally {
      gis.close()
    }
    destDir
  }

  private def resolveParamDir(designName: String, opts: CliOptions): Option[String] = {
    if (opts.synthetic) None
    else if (opts.paramDir.isDefined) opts.paramDir
    else {
      opts.paramArchive.flatMap { archive =>
        val f = new File(archive)
        if (f.exists()) {
          val dest = new File(s"simWorkspace/params/$designName")
          if (!new File(dest, "scala_input.bin").exists()) {
            extractTarGz(archive, dest)
          }
          Some(dest.getPath)
        } else {
          None
        }
      }
    }
  }

  /**
   * Load trained 4-bit sparse parameters (bundled real archive by default, --param-dir, or --synthetic),
   * run the bit-exact golden reference, elaborate FireFly-S RTL, and execute Verilator simulation.
   */
  def run(
      designName: String,
      inputFMap: FMap,
      layerSpecs: Seq[LayerSpec],
      parallelCo: Seq[Int],
      step: Int = 4,
      opts: CliOptions = CliOptions()
  ): Unit = {
    require(layerSpecs.length == parallelCo.length, "layerSpecs and parallelCo lengths must match")
    val random = new Random(opts.seed)
    val weightBits = 4
    val resolvedDir = resolveParamDir(designName, opts)

    val (fMapNum, weight, bias, threshold, reshapeInput) = resolvedDir match {
      case Some(dir) =>
        val (inDims, inData) = readSeqFromBinaryFile(s"$dir/scala_input.bin")
        val nSamples = inDims(1)
        val w = parallelCo.indices.map { l =>
          val (dims, data) = readSeqFromBinaryFile(s"$dir/scala_weight_$l.bin")
          seqReshape(data, dims).asInstanceOf[Seq[Seq[Seq[Seq[Int]]]]].map(_.map(_.flatten))
        }
        val b = parallelCo.indices.map(l => readSeqFromBinaryFile(s"$dir/scala_bias_$l.bin")._2)
        val th = parallelCo.init.indices.map(l => readSeqFromBinaryFile(s"$dir/scala_thres_$l.bin")._2)
        val reshaped = seqReshape(inData, inDims)
          .asInstanceOf[Seq[Seq[Seq[Seq[Seq[Int]]]]]]
          .transpose.map(_.transpose.map(_.map(_.flatten).transpose))
        (nSamples, w, b, th, reshaped)

      case None =>
        val nSamples = opts.batch
        val maxVal = (1 << (weightBits - 1)) - 1
        val minVal = -(1 << (weightBits - 1))
        def randSparseWeight(): Int = {
          if (random.nextDouble() < opts.weightSparsity) 0
          else {
            var v = 0
            while (v == 0) v = minVal + random.nextInt(maxVal - minVal + 1)
            v
          }
        }
        val w = layerSpecs.map { spec =>
          Seq.fill(spec.co, spec.ci, spec.kh * spec.kw)(randSparseWeight())
        }
        val b = layerSpecs.map(spec => Seq.fill(spec.co)(random.nextInt(9) - 4))
        val th = layerSpecs.init.map(spec => Seq.fill(spec.co)(4 + random.nextInt(8)))
        val reshaped = Seq.fill(nSamples, inputFMap.channel, inputFMap.area, step)(
          if (random.nextDouble() < opts.inputFireRate) 1 else 0
        )
        (nSamples, w, b, th, reshaped)
    }

    val mask = weight.map(_.map(_.map(_.map(v => if (v != 0) 1 else 0))))
    val vMemBits = resolvedDir match {
      case Some(_) => bias.map(_.map(howManyBits).max + 3)
      case None    => bias.map(b => scala.math.max(12, b.map(howManyBits).max + 3))
    }

    val layer = NetworkBuilder(
      inputFMap,
      layerSpecs.zipWithIndex.map { case (spec, idx) =>
        val k = Kernel(spec.kw, spec.kh, spec.ci, spec.co)
        if (spec.isLinear) {
          Linear(k, NoFireNode(spec.outVMemWidth, step = step))
        } else {
          val node = VectorLIFNode(vMemBits(idx), threshold(idx), step = step)
          spec.padding match {
            case Some(p) => Conv2d(k, node, p, spec.pooling, stride = spec.stride)
            case None    => Conv2d(k, node, spec.pooling, stride = spec.stride)
          }
        }
      }
    )

    val fifoDepth = Seq.fill(layer.length)(0)
    val padChannelOut = (layer, parallelCo).zipped.map((l, pCo) =>
      (pCo - l.kernel.channelOut % pCo) % pCo + l.kernel.channelOut
    )
    val tileCo = (padChannelOut, parallelCo).zipped.map(_ / _)
    val tileCi = Seq(1) ++ tileCo.init
    val parallelCi = Seq(layer.head.kernel.channelIn) ++ parallelCo.init
    val padChannelIn = (tileCi, parallelCi).zipped.map(_ * _)

    val totalWeights = weight.map(_.map(_.map(_.length).sum).sum).sum
    val zeroWeights = weight.map(_.map(_.map(_.count(_ == 0)).sum).sum).sum
    val actualWeightSparsity = if (totalWeights == 0) 0.0 else zeroWeights.toDouble / totalWeights
    println(
      f"[$designName] layers=${layer.length} batch=$fMapNum parallelCo=$parallelCo " +
        f"weightSparsity=${actualWeightSparsity * 100}%.2f%%"
    )

    // Pad weight, bias, and mask tensors to hardware channel tiling
    val padWeight = layer.indices.map(l =>
      expandSeq(weight(l), Seq(padChannelOut(l), padChannelIn(l), layer(l).kernel.area), 0)
        .asInstanceOf[Seq[Seq[Seq[Int]]]]
    )
    val padBias = layer.indices.map(l =>
      expandSeq(bias(l), Seq(padChannelOut(l)), 0).asInstanceOf[Seq[Int]]
    )
    val padMask = layer.indices.map(l =>
      expandSeq(mask(l), Seq(padChannelOut(l), padChannelIn(l), layer(l).kernel.area), 0)
        .asInstanceOf[Seq[Seq[Seq[Int]]]]
    )

    // Pack compressed non-zero weights, biases, and bitmaps per output lane
    val initWeight = layer.indices.map { l =>
      (0 until parallelCo(l)).map { i =>
        val nz = padWeight(l).zipWithIndex
          .collect { case (elem, idx) if idx % parallelCo(l) == i => elem }
          .flatMap(_.transpose.flatten)
          .filter(_ != 0)
        if (nz.isEmpty) List(0) else nz
      }
    }
    val initBias = layer.indices.map { l =>
      (0 until parallelCo(l)).map { i =>
        padBias(l).zipWithIndex.collect { case (elem, idx) if idx % parallelCo(l) == i => elem }
      }
    }
    val initMask = layer.indices.map { l =>
      (0 until parallelCo(l)).map { i =>
        padMask(l).zipWithIndex
          .collect { case (elem, idx) if idx % parallelCo(l) == i => elem }
          .flatMap(_.transpose.flatMap(_.grouped(parallelCi(l)).toList.map(seq2BigInt(_))))
      }
    }

    // Optimize BRAM/LUTRAM port packing across layers
    val (weightRamNum, weightPortList) = layer.indices.map { l =>
      val wWidth = initWeight(l).flatten.map(howManyBits).max
      val (ramNum, portList, _) = ResourceOptimizer.minResourceUsageWithPlan(
        wWidth, initWeight(l).map(_.length), 2, isPow2 = true
      )
      (ramNum, portList)
    }.unzip
    val (biasRamNum, biasPortList) = layer.indices.map { l =>
      val bWidth = initBias(l).flatten.map(howManyBits).max
      val (ramNum, portList, _) = ResourceOptimizer.minResourceUsageWithPlan(
        bWidth, Seq.fill(parallelCo(l))(tileCo(l)), 2, isPow2 = true
      )
      (ramNum, portList)
    }.unzip
    val (maskRamNum, maskPortList) = layer.indices.map { l =>
      val mWidth = parallelCi(l)
      val (ramNum, portList, _) = ResourceOptimizer.minResourceUsageWithPlan(
        mWidth, Seq.fill(parallelCo(l))(tileCo(l) * layer(l).kernel.area * tileCi(l)), 2, isPow2 = true
      )
      (ramNum, portList)
    }.unzip

    println(s"[$designName] RAM blocks -> weight: ${weightRamNum.sum}, bias: ${biasRamNum.sum}, mask: ${maskRamNum.sum}")

    opts.emitVerilog.foreach { outDir =>
      new File(outDir).mkdirs()
      SpinalConfig(targetDirectory = outDir).generateVerilog {
        val dut = FireFlyS(
          layer, fifoDepth, initMask, maskPortList,
          initBias, biasPortList, initWeight, weightPortList
        )
        dut.setDefinitionName(designName)
        dut
      }
      println(s"[$designName] Generated synthesizable Verilog in $outDir/$designName.v")
      return
    }

    // Compute bit-exact golden software reference
    val fMap = Array.ofDim[Int](fMapNum, padChannelIn.head, layer.head.inputFMap.area, step) +:
      layer.indices.map(l => Array.ofDim[Int](fMapNum, padChannelOut(l), layer(l).outputFMap.area, step))

    for {
      n  <- 0 until fMapNum
      ci <- 0 until padChannelIn.head
      i  <- 0 until layer.head.inputFMap.area
      ts <- 0 until step
    } {
      fMap.head(n)(ci)(i)(ts) = reshapeInput(n)(ci)(i)(ts)
    }

    val initInput = fMap.head.map(
      _.transpose.map(_.grouped(parallelCi.head).toList.map(_.transpose.map(seq2BigInt(_, unsigned = true))))
    )

    val t0 = System.nanoTime()
    for {
      n <- 0 until fMapNum
      l <- layer.indices
    } {
      val curLayer = layer(l)
      val curFMapIn = fMap(l)(n)
      val curFMapOut = fMap(l + 1)(n)
      val curW = padWeight(l)
      val curB = padBias(l)
      val inW = curLayer.inputFMap.width
      val inH = curLayer.inputFMap.height
      val kh = curLayer.kernel.height
      val kw = curLayer.kernel.width

      if (curLayer.method == "Conv2d") {
        val actW = curLayer.paddedFMap.width - kw + 1
        val actH = curLayer.paddedFMap.height - kh + 1
        val padL = curLayer.padding.left
        val padU = curLayer.padding.up
        val outW = curLayer.outputFMap.width

        for {
          fh  <- 0 until actH
          fw  <- 0 until actW
          tCo <- 0 until tileCo(l)
          pCo <- 0 until parallelCo(l)
        } {
          val co = tCo * parallelCo(l) + pCo
          val omw = fw % curLayer.pooling.width
          val omh = fh % curLayer.pooling.height
          val fmw = fw / curLayer.pooling.width
          val fmh = fh / curLayer.pooling.height
          val outPos = fmw + fmh * outW
          var vMem = 0

          for (ts <- 0 until step) {
            var wSum = 0
            var ky = 0
            while (ky < kh) {
              val fy = fh + ky - padU
              if (fy >= 0 && fy < inH) {
                var kx = 0
                while (kx < kw) {
                  val fx = fw + kx - padL
                  if (fx >= 0 && fx < inW) {
                    val inPos = fx + fy * inW
                    val kIdx = kx + ky * kw
                    var ci = 0
                    while (ci < padChannelIn(l)) {
                      if (curFMapIn(ci)(inPos)(ts) != 0) {
                        wSum += curW(co)(ci)(kIdx)
                      }
                      ci += 1
                    }
                  }
                  kx += 1
                }
              }
              ky += 1
            }

            vMem = updateVMem(curLayer.node, vMem, wSum, curB(co))
            val fired = checkThreshold(curLayer.node, vMem, co)
            val outVal = curLayer.node match {
              case _: NoFireNode => vMem
              case _             => if (fired) 1 else 0
            }
            if (fired || ts == step - 1) vMem = 0
            if (omh == 0 && omw == 0) curFMapOut(co)(outPos)(ts) = outVal
            else curFMapOut(co)(outPos)(ts) |= outVal
          }
        }
      } else if (curLayer.method == "Linear") {
        for {
          tCo <- 0 until tileCo(l)
          pCo <- 0 until parallelCo(l)
        } {
          val co = tCo * parallelCo(l) + pCo
          var vMem = 0
          for (ts <- 0 until step) {
            var wSum = 0
            var ky = 0
            while (ky < kh) {
              var kx = 0
              while (kx < kw) {
                val inPos = kx + ky * inW
                val kIdx = kx + ky * kw
                var ci = 0
                while (ci < padChannelIn(l)) {
                  if (curFMapIn(ci)(inPos)(ts) != 0) {
                    wSum += curW(co)(ci)(kIdx)
                  }
                  ci += 1
                }
                kx += 1
              }
              ky += 1
            }
            vMem = updateVMem(curLayer.node, vMem, wSum, curB(co))
            val fired = checkThreshold(curLayer.node, vMem, co)
            val outVal = curLayer.node match {
              case _: NoFireNode => vMem
              case _             => if (fired) 1 else 0
            }
            if (fired || ts == step - 1) vMem = 0
            curFMapOut(co)(0)(ts) = outVal
          }
        }
      } else {
        throw new IllegalArgumentException(s"Unsupported layer method: ${curLayer.method}")
      }
    }
    val swMs = (System.nanoTime() - t0) / 1e6

    val refOutputs = for {
      n   <- 0 until fMapNum
      pos <- 0 until layer.last.outputFMap.area
      tCo <- 0 until tileCo.last
      pCo <- 0 until parallelCo.last
    } yield {
      fMap.last(n)(tCo * parallelCo.last + pCo)(pos)(step - 1)
    }
    println(f"[$designName] Golden reference done in $swMs%.1f ms | refOutputs=${refOutputs.length}")

    val compiled = SimConfig.allOptimisation.compile {
      val dut = FireFlyS(
        layer, fifoDepth, initMask, maskPortList,
        initBias, biasPortList, initWeight, weightPortList
      )
      dut.setDefinitionName(designName)
      dut
    }

    compiled.doSim(seed = opts.seed) { dut =>
      dut.clockDomain.forkStimulus(period = 10)
      SimTimeout(1000000000L)

      val scoreBoard = ScoreboardInOrder[Int]()
      refOutputs.foreach(scoreBoard.pushRef)

      var simIndex = 0
      var fMapIndex = 0
      var tileCiIndex = 0
      var timeStepIndex = 0

      StreamMonitor(dut.io.input, dut.clockDomain) { _ =>
        if (simIndex < fMapNum) {
          timeStepIndex += 1
          if (timeStepIndex >= step) {
            timeStepIndex = 0
            tileCiIndex += 1
            if (tileCiIndex >= tileCi.head) {
              tileCiIndex = 0
              fMapIndex += 1
              if (fMapIndex >= layer.head.inputFMap.area) {
                fMapIndex = 0
                simIndex += 1
              }
            }
          }
        }
      }

      dut.clockDomain.onSamplings {
        if (simIndex < fMapNum) {
          dut.io.input.payload #= initInput(simIndex)(fMapIndex)(tileCiIndex)(timeStepIndex)
          dut.io.input.valid #= true
        } else {
          dut.io.input.payload.randomize()
          dut.io.input.valid #= false
        }
        dut.io.output.ready #= true
      }

      val outputsPerImage = layer.last.kernel.channelOut
      var firstImageDoneCycle = -1L

      StreamMonitor(dut.io.output, dut.clockDomain) { payload =>
        payload.foreach(x => scoreBoard.pushDut(x.toInt))
        if (firstImageDoneCycle < 0 && scoreBoard.matches >= outputsPerImage) {
          firstImageDoneCycle = simTime() / 10L
        }
      }

      dut.clockDomain.waitActiveEdgeWhere {
        val done = scoreBoard.matches >= refOutputs.length
        if (done) {
          val time = simTime()
          val cycles = time / 10L
          val cyclesPerImage = cycles.toDouble / fMapNum
          val endToEndFps = (opts.freqMHz * 1e6) / cyclesPerImage
          val steadyCyclesPerImage =
            if (fMapNum > 1 && firstImageDoneCycle > 0)
              (cycles - firstImageDoneCycle).toDouble / (fMapNum - 1)
            else
              cyclesPerImage
          val steadyFps = (opts.freqMHz * 1e6) / steadyCyclesPerImage
          val dataSource = resolvedDir.getOrElse("synthetic")
          println(
            f"""
               |==================================================
               |Simulation PASSED (bit-exact): $designName
               |  source              : $dataSource
               |  simCycles           : $cycles (batch = $fMapNum)
               |  cycles / img (e2e)  : $cyclesPerImage%.1f -> $endToEndFps%.2f FPS @ ${opts.freqMHz}%.2f MHz
               |  cycles / img (ss)   : $steadyCyclesPerImage%.1f -> $steadyFps%.2f FPS @ ${opts.freqMHz}%.2f MHz
               |==================================================""".stripMargin
          )
        }
        done
      }
    }
  }

  private def updateVMem(node: BasicNodeTrait, vMem: Int, wSum: Int, bias: Int): Int = node match {
    case _: IFNode | _: VectorIFNode | _: NoFireNode =>
      vMem + wSum + bias
    case lifNode: LIFNode =>
      vMem / (lifNode.tau / (lifNode.tau - 1)) + (wSum + bias) / lifNode.tau
    case vLifNode: VectorLIFNode =>
      vMem / (vLifNode.tau / (vLifNode.tau - 1)) + (wSum + bias) / vLifNode.tau
    case _ =>
      throw new IllegalArgumentException("Unsupported node type")
  }

  private def checkThreshold(node: BasicNodeTrait, vMem: Int, co: Int): Boolean = node match {
    case _: NoFireNode => false
    case ifNode: IFNode => vMem > ifNode.threshold
    case lifNode: LIFNode => vMem > lifNode.threshold
    case vIFNode: VectorIFNode =>
      vMem > (if (co < vIFNode.threshold.length) vIFNode.threshold(co) else vIFNode.threshold.max)
    case vLifNode: VectorLIFNode =>
      vMem > (if (co < vLifNode.threshold.length) vLifNode.threshold(co) else vLifNode.threshold.max)
    case _ =>
      throw new IllegalArgumentException("Unsupported node type")
  }
}
