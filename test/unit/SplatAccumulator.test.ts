import * as THREE from "three";
import { expect, test } from "vitest";
import { SplatAccumulator } from "../../src/SplatAccumulator";

test("packed coordinates can use a stable origin without moving the sort eye", () => {
  const camera = new THREE.PerspectiveCamera();
  camera.position.set(0, 0, 100000);
  const previous = new SplatAccumulator({ extSplats: false });
  const next = new SplatAccumulator({ extSplats: false });
  const options = {
    renderer: {} as THREE.WebGLRenderer,
    scene: new THREE.Scene(),
    timer: new THREE.Timer(),
    camera,
    sortRadial: true,
    renderSize: new THREE.Vector2(800, 600),
    previous,
  };
  const origin = new THREE.Vector3();
  next.prepareGenerate({ ...options, packedOrigin: origin });
  expect(SplatAccumulator.viewCenterUniform.value).toEqual(camera.position);
  expect(SplatAccumulator.packedOriginUniform.value).toEqual(origin);
  expect(next.viewOrigin).toEqual(camera.position);

  origin.z = 500;
  camera.position.z = 200;
  previous.prepareGenerate({ ...options, previous: next });
  expect(previous.packedOrigin).toEqual(camera.position);
  expect(SplatAccumulator.packedOriginUniform.value).toEqual(camera.position);
  expect(next.packedOrigin.z).toBe(0);
  expect(next.viewOrigin.z).toBe(100000);
});
