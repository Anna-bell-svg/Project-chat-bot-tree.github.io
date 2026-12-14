# Sàng lọc bệnh lá nhãn

Trang web chạy hoàn toàn trên trình duyệt bằng TensorFlow.js. Ảnh được xử lý ngay trên thiết bị của người dùng và không được gửi lên máy chủ.

## Cấu trúc thư mục

```
longan-ai/
├── longan_ai.py          # huấn luyện, kiểm thử, chuyển đổi mô hình
├── data/                 # ảnh huấn luyện (KHÔNG đưa lên GitHub)
├── .gitignore
├── README.md
└── docs/                 # trang web, GitHub Pages đọc từ đây
    ├── index.html
    ├── styles.css
    ├── app.js
    ├── .nojekyll
    ├── labels.json       # tạo bởi tfjs-export (khi có mô hình)
    └── model/            # tạo bởi tfjs-export (khi có mô hình)
```

## Đưa lên GitHub Pages lần đầu

Trang đã sử dụng được ngay, kể cả khi chưa có mô hình. Lúc đó trang hiển thị thông báo "Công cụ đang được hoàn thiện".

1. Tạo repository mới trên GitHub, ví dụ `longan-ai`. GitHub Pages miễn phí cho repository công khai.
2. Mở terminal trong thư mục project và chạy:

```
git init
git add docs .gitignore README.md longan_ai.py
git commit -m "Trang web sàng lọc bệnh lá nhãn"
git branch -M main
git remote add origin https://github.com/<tên-bạn>/longan-ai.git
git push -u origin main
```

3. Vào **Settings → Pages**. Ở mục **Build and deployment**, chọn **Source: Deploy from a branch**, **Branch: main**, thư mục **/docs**, rồi bấm **Save**.
4. Sau một đến hai phút, trang sẽ chạy tại `https://<tên-bạn>.github.io/longan-ai/`.

## Thêm mô hình khi đã huấn luyện xong

1. Chạy `tfjs-export` để tạo `docs/model/` và `docs/labels.json`. Có thể chạy trên Google Colab như hướng dẫn trước.
2. Kiểm tra trên máy:

```
cd docs
python -m http.server 8000
```

Mở `http://localhost:8000`. Đừng nhấp đúp mở `index.html` trực tiếp, vì trình duyệt sẽ chặn việc tải mô hình.

3. Đẩy lên GitHub:

```
git add docs
git commit -m "Cập nhật mô hình"
git push
```

4. Chờ một đến hai phút rồi tải lại trang. Trình duyệt có thể lưu cache, nên hãy nhấn Ctrl+F5 hoặc mở cửa sổ ẩn danh.

## Xem trước giao diện

Thêm `?preview=1` vào địa chỉ trang, ví dụ `https://<tên-bạn>.github.io/longan-ai/?preview=1`. Trang sẽ hiện một thẻ kết quả minh họa, có ghi rõ là minh họa.

## Lưu ý

- Không đưa `data/` hoặc ảnh cá nhân lên repository. `.gitignore` đã loại trừ các thư mục và file này.
- Công cụ chỉ hỗ trợ sàng lọc. Mọi khuyến nghị cần được cán bộ khuyến nông hoặc kỹ sư nông nghiệp xác nhận trước khi xử lý.
- Sau khi sửa nội dung khuyến nghị trong `DISEASE_INFO`, chạy lại `tfjs-export` để cập nhật `docs/labels.json`.
- Trang dùng TensorFlow.js từ CDN, nên cần có mạng khi tải trang lần đầu.
