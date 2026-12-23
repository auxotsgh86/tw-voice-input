// 剪貼簿降級複製測試，執行方式：node --test tests/clipboard.test.mjs
import assert from "node:assert/strict";
import { beforeEach, test } from "node:test";

import { copyWithExecCommand } from "../static/clipboard.js";

let selected;
let copied;
let attached;
let execResult;

function makeInput(value = "") {
  return {
    value,
    style: {},
    focus() {},
    select() {
      selected = this;
    },
    remove() {
      attached.delete(this);
    },
  };
}

beforeEach(() => {
  selected = null;
  copied = null;
  attached = new Set();
  execResult = () => true;
  globalThis.document = {
    createElement: () => makeInput(),
    body: { appendChild: (el) => attached.add(el) },
    execCommand: () => {
      const ok = execResult();
      if (ok) copied = selected.value;
      return ok;
    },
  };
});

test("沒有輸入框時（歷史紀錄）複製指定文字，並移除暫時元素", () => {
  assert.equal(copyWithExecCommand("歷史文字"), true);
  assert.equal(copied, "歷史文字");
  assert.equal(attached.size, 0);
});

test("有輸入框時複製並選取該輸入框", () => {
  const input = makeInput("目前文字");
  assert.equal(copyWithExecCommand("目前文字", input), true);
  assert.equal(copied, "目前文字");
  assert.equal(selected, input);
});

test("瀏覽器拒絕或拋出例外時回傳 false，且不留下暫時元素", () => {
  execResult = () => false;
  assert.equal(copyWithExecCommand("文字"), false);
  execResult = () => {
    throw new Error("blocked");
  };
  assert.equal(copyWithExecCommand("文字"), false);
  assert.equal(attached.size, 0);
});
