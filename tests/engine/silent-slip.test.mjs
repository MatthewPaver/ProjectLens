// A moved finish that the update never mentions is a finding; a mentioned move is not.
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { it } from "node:test";

const require = createRequire(import.meta.url);
const E = require("../../docs/engine/projectlens-engine.js");
const dates = { previousFinish: "2026-03-31", currentFinish: "2026-09-30" };

it("flags an update that says nothing about a six-month slip", () => {
  const r = E.detectScheduleClaims("Good progress on groundworks this month. Steel frame started.", dates);
  assert.equal(r.contradiction, null);
  assert.ok(r.silentMove);
});

it("does not flag an update that mentions the delay", () => {
  const r = E.detectScheduleClaims("Groundworks were delayed by ground conditions.", dates);
  assert.equal(r.silentMove, null);
});

it("does not flag silence when the finish did not move", () => {
  const r = E.detectScheduleClaims("Good progress this month.", { previousFinish: "2026-03-31", currentFinish: "2026-03-31" });
  assert.equal(r.silentMove, null);
});

it("ignores moves of 14 days or less", () => {
  const r = E.detectScheduleClaims("Good progress this month.", { previousFinish: "2026-03-31", currentFinish: "2026-04-10" });
  assert.equal(r.silentMove, null);
});

it("does not call 'not on track' silent", () => {
  assert.equal(E.detectScheduleClaims("The programme is not on track.", dates).silentMove, null);
});
