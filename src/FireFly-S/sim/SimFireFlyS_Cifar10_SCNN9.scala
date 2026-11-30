import FireFlySSimRunner.LayerSpec

/**
 * End-to-end Verilator verification for SCNN9 on CIFAR-10 (Tables II & VI in FireFly-S TCAS-I 2025).
 * Loads the trained 4-bit quantized sparse weights and real test inputs from `data/params/scnn9_cifar10.tar.gz`.
 */
object SimFireFlyS_Cifar10_SCNN9 {

  def main(args: Array[String]): Unit = {
    val opts = FireFlySSimRunner.parseArgs(
      args,
      defaultBatch = 8,
      defaultParamArchive = Some("data/params/scnn9_cifar10.tar.gz"),
      defaultWeightSparsity = 0.861,
      defaultFireRate = 0.15
    )

    val specs = Seq(
      LayerSpec(3, 3,  16,  32, pooling = Pooling(2, 2)),
      LayerSpec(3, 3,  32,  32),
      LayerSpec(3, 3,  32,  63, pooling = Pooling(2, 2)),
      LayerSpec(3, 3,  63,  64),
      LayerSpec(3, 3,  64, 128, pooling = Pooling(2, 2)),
      LayerSpec(3, 3, 128, 128),
      LayerSpec(3, 3, 128, 254, pooling = Pooling(2, 2)),
      LayerSpec(3, 3, 254, 250),
      LayerSpec(2, 2, 250,  10, isLinear = true, outVMemWidth = 11)
    )

    FireFlySSimRunner.run(
      designName = "FireFlyS_Cifar10_SCNN9",
      inputFMap = FMap(32, 32, 16),
      layerSpecs = specs,
      parallelCo = Seq(32, 16, 21, 13, 26, 13, 20, 10, 1),
      step = 4,
      opts = opts
    )
  }
}
