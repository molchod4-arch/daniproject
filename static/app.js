const HEBREW_LETTERS = [
  "א", "ב", "ג", "ד", "ה", "ו", "ז", "ח", "ט", "י", "כ", "ך", "ל", "מ", "ם",
  "נ", "ן", "ס", "ע", "פ", "ף", "צ", "ץ", "ק", "ר", "ש", "ת",
];

let activeLetterInput = null;

function bindLetterInputFocus(input) {
  if (!input) return;
  input.addEventListener("focus", () => { activeLetterInput = input; });
  // ברגע שהמשתמש נגע בערך (הקליד, או שהלוח מילא אותו) - זה כבר לא
  // "ניחוש לא מאושר" אלא ערך שהמשתמש ראה/קבע בעצמו
  input.addEventListener("input", () => input.classList.remove("suggested-letter"));
}

function focusNextLetterInput(current) {
  const inputs = Array.from(document.querySelectorAll('input[name="letter"]'));
  const idx = inputs.indexOf(current);
  if (idx >= 0 && idx + 1 < inputs.length) {
    inputs[idx + 1].focus();
  }
}

function initLetterPalette() {
  const palette = document.getElementById("letter-palette");
  if (!palette) return;

  HEBREW_LETTERS.forEach((letter) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "letter-btn";
    btn.textContent = letter;
    btn.addEventListener("click", () => {
      if (!activeLetterInput) return;
      activeLetterInput.value = letter;
      activeLetterInput.classList.remove("suggested-letter");
      focusNextLetterInput(activeLetterInput);
    });
    palette.appendChild(btn);
  });

  document.querySelectorAll('input[name="letter"]').forEach(bindLetterInputFocus);
}

function addRow() {
  const tbody = document.querySelector("#letters-table tbody");
  const newRow = tbody.rows[0].cloneNode(true);
  newRow.querySelectorAll("input").forEach((el) => { el.value = ""; el.checked = false; });
  newRow.querySelectorAll("img").forEach((el) => el.remove());
  newRow.querySelectorAll(".badge").forEach((el) => el.remove());
  newRow.querySelectorAll("button[onclick='splitRow(this)']").forEach((el) => el.remove());
  newRow.classList.remove("suspected-merge");
  tbody.appendChild(newRow);
  bindLetterInputFocus(newRow.querySelector('input[name="letter"]'));
}

function removeRow(btn) {
  const tbody = document.querySelector("#letters-table tbody");
  if (tbody.rows.length > 1) {
    btn.closest("tr").remove();
  }
}

function splitRow(btn) {
  const row = btn.closest("tr");
  const clone = row.cloneNode(true);
  // ניחוש התחלתי - חצי מהרוחב לכל צד; יש להתאים ידנית לפי התצוגה בפועל
  [row, clone].forEach((r) => {
    const widthInput = r.querySelector('input[name="width"]');
    if (widthInput && widthInput.value) {
      widthInput.value = (parseFloat(widthInput.value) / 2).toFixed(3);
    }
    r.querySelector('input[name="letter"]').value = "";
  });
  row.parentNode.insertBefore(clone, row.nextSibling);
  bindLetterInputFocus(clone.querySelector('input[name="letter"]'));
}

document.addEventListener("DOMContentLoaded", initLetterPalette);
