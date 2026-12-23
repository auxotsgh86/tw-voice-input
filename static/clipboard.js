/**
 * 剪貼簿降級複製（static/clipboard.js）
 *
 * navigator.clipboard 不可用或被拒絕時，改用 document.execCommand("copy")。
 */

/**
 * 複製指定文字，回傳是否成功。
 * 有傳入 inputEl 時直接全選該輸入框（失敗時保留選取，方便使用者手動複製）；
 * 沒有時以暫時的 textarea 承載 text，確保複製到的一定是指定文字。
 */
export function copyWithExecCommand(text, inputEl = null) {
  let target = inputEl;
  if (!target) {
    target = document.createElement("textarea");
    target.value = text;
    target.readOnly = true;
    target.style.position = "fixed";
    target.style.opacity = "0";
    document.body.appendChild(target);
  }

  try {
    target.focus();
    target.select();
    return Boolean(document.execCommand("copy"));
  } catch {
    return false;
  } finally {
    if (!inputEl) target.remove();
  }
}
