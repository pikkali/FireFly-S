import FireFlySSimRunner.LayerSpec

/**
 * End-to-end Verilator verification for SCNN7 on DVS-Gesture (Tables II & VI in FireFly-S TCAS-I 2025).
 * Loads the trained 4-bit quantized sparse weights and real test inputs from `data/params/scnn7_dvsg.tar.gz`.
 */
object SimFireFlyS_DvsGesture_SCNN7 {

  def main(args: Array[String]): Unit = {
    val opts = FireFlySSimRunner.parseArgs(
      args,
      defaultBatch = 8,
      defaultParamArchive = Some("data/params/scnn7_dvsg.tar.gz"),
      defaultWeightSparsity = 0.933,
      defaultFireRate = 0.12
    )

    val specs = Seq(
      LayerSpec(3, 3, 16,  19, pooling = Pooling(2, 2)),
      LayerSpec(3, 3, 19,  23),
      LayerSpec(3, 3, 23,  32, pooling = Pooling(2, 2)),
      LayerSpec(3, 3, 32,  47),
      LayerSpec(3, 3, 47,  63, pooling = Pooling(2, 2)),
      LayerSpec(3, 3, 63, 127),
      LayerSpec(6, 6, 127, 11, isLinear = true, outVMemWidth = 11)
    )

    FireFlySSimRunner.run(
      designName = "FireFlyS_DvsGesture_SCNN7",
      inputFMap = FMap(48, 48, 16),
      layerSpecs = specs,
      parallelCo = Seq(19, 23, 32, 16, 32, 19, 1),
      step = 4,
      opts = opts
    )
  }
}
