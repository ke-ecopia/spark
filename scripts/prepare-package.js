import { execFileSync } from "node:child_process";
import { existsSync } from "node:fs";

const usePrebuilt = process.env.SPARK_USE_PREBUILT_DIST === "1";
if (usePrebuilt) {
  const required = [
    "dist/spark.module.js",
    "dist/spark.cjs.js",
    "dist/types/index.d.ts",
  ];
  const missing = required.filter((path) => !existsSync(path));
  if (missing.length > 0) {
    throw new Error(
      `SPARK_USE_PREBUILT_DIST=1 but files are missing: ${missing.join(", ")}`,
    );
  }
  console.log("Using checked-in Spark distribution");
} else {
  execFileSync(
    process.platform === "win32" ? "npm.cmd" : "npm",
    ["run", "build:wasm"],
    {
      stdio: "inherit",
    },
  );
}
