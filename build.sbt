ThisBuild / version      := "1.0"
ThisBuild / scalaVersion := "2.12.18"
ThisBuild / organization := "org.FireFlyS"
ThisBuild / scalacOptions += "-target:jvm-1.8"

// SpinalHDL
val spinalVersion = "1.10.2a"
val spinalCore    = "com.github.spinalhdl" %% "spinalhdl-core" % spinalVersion
val spinalLib     = "com.github.spinalhdl" %% "spinalhdl-lib" % spinalVersion
val spinalIdslPlugin = compilerPlugin(
  "com.github.spinalhdl" %% "spinalhdl-idsl-plugin" % spinalVersion
)

lazy val FireFlyS = (project in file("."))
  .settings(
    name := "FireFly-S",
    Compile / unmanagedSourceDirectories ++= Seq(
      baseDirectory.value / "src" / "FireFly-S" / "source",
      baseDirectory.value / "src" / "Lib" / "source"
    ),
    Test / unmanagedSourceDirectories ++= Seq(
      baseDirectory.value / "src" / "FireFly-S" / "sim"
    ),
    libraryDependencies ++= Seq(
      spinalCore,
      spinalLib,
      spinalIdslPlugin
    )
  )

fork := true
