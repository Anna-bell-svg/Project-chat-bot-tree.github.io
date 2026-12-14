// app.js - Giao diện sàng lọc bệnh lá nhãn, chạy hoàn toàn trên trình duyệt bằng TensorFlow.js.
//
// Cần có hai file do "python longan_ai.py tfjs-export" tạo ra trong thư mục docs/:
//   docs/model/model.json   và   docs/labels.json
// Khi chưa có hai file này, trang vẫn mở được và báo "đang hoàn thiện".
// Xem trước giao diện với kết quả minh họa: thêm ?preview=1 vào địa chỉ trang.

const MODEL_URL = "model/model.json";
const LABELS_URL = "labels.json";

let model = null;
let labels = null;
let busy = false;

const $ = (id) => document.getElementById(id);

const isPreview = () =>
  typeof location !== "undefined" && new URLSearchParams(location.search).get("preview") === "1";

const TONE_BY_STATUS = { ok: "tone-ok", uncertain: "tone-warn", not_leaf: "tone-neutral" };
const TITLE_BY_STATUS = {
  ok: "Kết quả sàng lọc",
  uncertain: "Chưa đủ chắc chắn",
  not_leaf: "Không phải lá nhãn",
};

const PREVIEW_VIEW = {
  status: "ok",
  tone: "tone-ok",
  title: "Kết quả sàng lọc",
  name: "Nghi bệnh sương mai",
  conf: 0.87,
  message: "Hạn chế tưới đẫm lá vào buổi tối, cắt tỉa tán cho thông thoáng. " +
    "Nên liên hệ cán bộ khuyến nông để được hướng dẫn xử lý phù hợp.",
  top3: [
    { name: "Nghi bệnh sương mai", p: 0.87 },
    { name: "Lá khỏe mạnh", p: 0.08 },
    { name: "Nghi bệnh đốm lá", p: 0.03 },
  ],
};

function pct(x) {
  return `${Math.round(x * 100)}%`;
}

// Bản sao của decide_status() trong longan_ai.py. Hai bên phải giữ cùng logic.
function decideStatus(label, conf, info, threshold, rejectClass) {
  if (label === rejectClass) {
    return {
      status: "not_leaf",
      message: "Ảnh không phải lá nhãn. Vui lòng chụp lại gần một chiếc lá.",
    };
  }
  if (conf < threshold) {
    return {
      status: "uncertain",
      message: `Độ tin cậy ${pct(conf)} thấp hơn ngưỡng ${pct(threshold)}. ` +
        "Vui lòng chụp lại rõ hơn, đủ sáng và lấy nét vào lá.",
    };
  }
  const advice = (info[label] && info[label].advice) || "Chưa có khuyến nghị cho nhãn này.";
  return { status: "ok", message: advice };
}

// Trả về k cặp [nhãn, xác suất] có xác suất cao nhất.
function topK(probs, classes, k) {
  return Array.from(probs)
    .map((p, i) => [classes[i], p])
    .sort((a, b) => b[1] - a[1])
    .slice(0, k);
}

// Chuyển kết quả thô thành dữ liệu hiển thị. Hàm này không đụng đến DOM nên dễ kiểm thử.
function buildView(raw, info) {
  const nameOf = (c) => (info[c] && info[c].name) || c;
  return {
    status: raw.status,
    tone: TONE_BY_STATUS[raw.status] || "tone-neutral",
    title: TITLE_BY_STATUS[raw.status] || "Kết quả",
    name: nameOf(raw.label),
    conf: raw.conf,
    message: raw.message,
    top3: raw.top3.map(([c, p]) => ({ name: nameOf(c), p })),
  };
}

// Vẽ ảnh vào canvas đúng kích thước mô hình (kéo thẳng, giống Resize((S, S)) bên Python),
// rồi lấy pixel 0..255. Chuẩn hóa về [-1, 1] nằm trong mô hình nên không làm ở đây.
function imageToInput(imgEl, size) {
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d");
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(imgEl, 0, 0, size, size);
  return tf.tidy(() => tf.browser.fromPixels(canvas).toFloat().expandDims(0));
}

async function classifyImage(imgEl) {
  const size = labels.img_size;
  const input = imageToInput(imgEl, size);
  const output = model.predict(input);
  const probs = await output.data();
  input.dispose();
  output.dispose();

  const top3 = topK(probs, labels.classes, 3);
  const [label, conf] = top3[0];
  return {
    label,
    conf,
    top3,
    ...decideStatus(label, conf, labels.disease_info, labels.threshold, labels.reject_class),
  };
}

function setStatus(text, isError = false) {
  const el = $("status");
  el.textContent = text;
  el.classList.toggle("error", isError);
}

function setButtonsEnabled(on) {
  $("btn-cam").disabled = !on;
  $("btn-file").disabled = !on;
}

function showView(v) {
  const card = $("result");
  card.className = `card result ${v.tone}`;
  $("r-badge").textContent = v.title;
  $("r-name").textContent = v.name;
  $("r-conf").textContent = pct(v.conf);
  $("r-bar").style.width = `${Math.round(v.conf * 100)}%`;
  $("r-message").textContent = v.message;
  $("r-top").replaceChildren(...v.top3.map((t) => {
    const li = document.createElement("li");
    li.textContent = `${t.name}: ${pct(t.p)}`;
    return li;
  }));
  card.hidden = false;
  card.scrollIntoView({ behavior: "smooth", block: "start" });
  card.focus({ preventScroll: true });
}

function loadImage(img, url) {
  return new Promise((resolve, reject) => {
    img.onload = () => resolve();
    img.onerror = () => reject(new Error("không đọc được tệp ảnh"));
    img.src = url;
  });
}

async function handleFile(file) {
  if (!file || busy) return;
  if (!model) {
    setStatus("Công cụ đang được hoàn thiện, vui lòng quay lại sau.", true);
    return;
  }

  busy = true;
  setButtonsEnabled(false);
  $("result").hidden = true;
  setStatus("Đang đọc ảnh...");

  const url = URL.createObjectURL(file);
  try {
    await loadImage($("preview"), url);
    $("preview-card").hidden = false;
    setStatus("Đang phân tích...");
    const raw = await classifyImage($("preview"));
    showView(buildView(raw, labels.disease_info));
    setStatus("Hoàn tất. Đây chỉ là gợi ý sàng lọc.");
  } catch (err) {
    setStatus(`Không xử lý được ảnh này. Hãy thử ảnh JPEG hoặc PNG khác. (${err.message})`, true);
  } finally {
    URL.revokeObjectURL(url);
    busy = false;
    setButtonsEnabled(true);
  }
}

function resetView() {
  $("result").hidden = true;
  $("preview-card").hidden = true;
  $("preview").removeAttribute("src");
  if (isPreview()) {
    setStatus("Chế độ xem trước.");
  } else {
    setStatus(model
      ? "Sẵn sàng. Chụp hoặc chọn ảnh lá nhãn."
      : "Công cụ đang được hoàn thiện, vui lòng quay lại sau.");
  }
  window.scrollTo({ top: 0, behavior: "smooth" });
}

async function init() {
  if (isPreview()) {
    $("banner").hidden = false;
    setStatus("Chế độ xem trước.");
    showView(PREVIEW_VIEW);
    return;
  }

  if (typeof tf === "undefined") {
    setStatus("Không tải được thư viện TensorFlow.js. Hãy kiểm tra mạng và tải lại trang.", true);
    return;
  }

  setStatus("Đang tải mô hình, lần đầu có thể mất vài giây...");
  try {
    labels = await (await fetch(LABELS_URL)).json();
    model = await tf.loadGraphModel(MODEL_URL);
    // Chạy thử một lần để khởi tạo trước. Lần phân tích đầu tiên sẽ nhanh hơn.
    tf.tidy(() => {
      model.predict(tf.zeros([1, labels.img_size, labels.img_size, 3]));
    });
    setStatus("Sẵn sàng. Chụp hoặc chọn ảnh lá nhãn.");
    setButtonsEnabled(true);
  } catch (err) {
    model = null;
    setStatus("Công cụ đang được hoàn thiện, vui lòng quay lại sau.", true);
    console.warn("Chưa tải được mô hình:", err);
  }
}

function wire() {
  $("btn-cam").addEventListener("click", () => $("cam").click());
  $("btn-file").addEventListener("click", () => $("file").click());
  for (const id of ["cam", "file"]) {
    $(id).addEventListener("change", (e) => {
      const file = e.target.files[0];
      e.target.value = ""; // cho phép chọn lại cùng một ảnh
      handleFile(file);
    });
  }
  $("again").addEventListener("click", resetView);
}

// Xuất hàm thuần để kiểm thử bằng Node. Trong trình duyệt, module không tồn tại.
if (typeof module !== "undefined" && module.exports) {
  module.exports = { decideStatus, pct, topK, buildView };
}

if (typeof document !== "undefined") {
  document.addEventListener("DOMContentLoaded", () => {
    wire();
    init();
  });
}
