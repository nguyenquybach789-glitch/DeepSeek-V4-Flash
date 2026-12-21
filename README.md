# DeepSeek-V4-Flash · Mô phỏng khối nhân A × X

Chương trình C11 tính `attn.hc_pre.y` trong pha prefill. Mỗi token có 4 hệ số FP32 và 4 vector BF16, mỗi vector dài 4096 phần tử. Chương trình nhân và cộng dồn bằng FP32, làm tròn về BF16 theo quy tắc gần nhất, hòa chọn chẵn (RNE), rồi ghi vào bộ đệm RAB.

## Chạy kiểm thử 5 layer

Mở terminal ở thư mục chứa Makefile. Nếu nhận dự án dạng ZIP, hãy giải nén trước. Nếu dùng Git, chạy hai lệnh sau để lấy mã nguồn.

```sh
git clone https://github.com/nguyenquybach789-glitch/DeepSeek-V4-Flash.git
cd DeepSeek-V4-Flash
```

### Windows PowerShell

Cần GCC và GNU Make. Nếu dùng MSYS2, mở terminal **UCRT64** để cài công cụ.

```sh
pacman -S --needed mingw-w64-ucrt-x86_64-gcc mingw-w64-ucrt-x86_64-make
```

Thêm thư mục chứa các công cụ vào PATH của phiên PowerShell hiện tại. Đổi đường dẫn nếu cài MSYS2 ở vị trí khác.

```powershell
$env:Path = "C:\msys64\ucrt64\bin;$env:Path"
.\make.bat verify
```

### Linux và macOS

Trên Ubuntu/Debian, cài công cụ bằng `sudo apt install build-essential`. Trên macOS, chạy `xcode-select --install` nếu chưa có bộ công cụ dòng lệnh. Sau đó chạy:

```sh
make verify
```

Kết quả mong đợi là **PASS 5/5 layers**. Trên bộ dữ liệu đi kèm, cả 5 layer đều khớp từng bit (BIT-EXACT).

## Các lệnh thường dùng

| Windows | Linux / macOS | Tác dụng |
|---|---|---|
| `.\make.bat` | `make` | Biên dịch chương trình |
| `.\make.bat run` | `make run` | Đọc X và A của layer 00, ghi đè `data/out_y.txt` |
| `.\make.bat verify` | `make verify` | So sánh Y của 5 layer và in báo cáo |
| `.\make.bat clean` | `make clean` | Xóa file thực thi do Makefile tạo |
| `.\make.bat help` | `make help` | Xem danh sách lệnh |

## Chạy với dữ liệu thật

**Thư mục data/ đã chứa đủ dữ liệu cho 5 layer.** Giữ khoảng trắng trong tên thư mục và lưu ý tên file A của layer 00 dùng dấu gạch dưới.

```text
data/
├── layer 00/
│   ├── in_x.txt
│   ├── attn_hc_pre_pre.txt
│   ├── attn.hc_pre.y.txt
│   └── out.txt
├── layer 01/
│   ├── attn.hc_pre.pre.txt
│   ├── attn.hc_pre.y.txt
│   └── out.txt
├── layer 02/    (như layer 01)
├── layer 03/    (như layer 01)
└── layer 04/    (như layer 01, có thể bỏ out.txt)
```

Mỗi dòng chứa một giá trị hex theo thứ tự row-major. Có thể thêm dòng tiêu đề bắt đầu bằng `//`.

| Tensor | Kích thước | Số giá trị | Định dạng |
|---|---|---:|---|
| X hoặc out của layer trước | 256 × 4 × 4096 | 4.194.304 | BF16, 4 chữ số hex |
| A | 256 × 4 | 1.024 | FP32, 8 chữ số hex |
| Y | 256 × 4096 | 1.048.576 | BF16, 4 chữ số hex |

Với một bộ X và A tùy chọn, biên dịch trước rồi truyền ba đường dẫn theo thứ tự X, A, Y. Thư mục đích phải tồn tại.

```powershell
.\test\app.exe "data/layer 00/in_x.txt" "data/layer 00/attn_hc_pre_pre.txt" "data/out_y.txt"
```

Trên Linux/macOS, thay `.\test\app.exe` bằng `./test/app`.

## Đọc kết quả verify

Layer 00 lấy X từ `in_x.txt`. Layer 01–04 lấy X từ `out.txt` golden của layer trước. Mỗi layer so Y tính được với `attn.hc_pre.y.txt`. Y chỉ có một vector mỗi token, còn đầu ra của cả layer có bốn vector. Bài kiểm tra đánh giá riêng khối nhân ở từng layer.

Với C là giá trị mô phỏng và G là golden, một phần tử vượt dung sai khi:

```text
abs(C[i] - G[i]) > 0.001 * RMS(G) + 0.015625 * abs(G[i])
```

- **PASS** khi tỷ lệ vượt dung sai ≤ 1%, RMSE/RMS ≤ 0,01 và không có NaN/Inf. Nếu golden toàn 0, kết quả cũng phải toàn 0.
- **BIT-EXACT** khi tất cả các bit đều trùng. MAE và MaxAE lần lượt là sai số tuyệt đối trung bình và lớn nhất.
- Xem [báo cáo mẫu](test/golden_report.txt). Để lưu lần chạy mới, dùng `.\make.bat verify > verify.txt` hoặc `make verify > verify.txt`.

## Tra cứu mã nguồn

- [include/config.h](include/config.h) chứa kích thước tensor. [include/data_structure.h](include/data_structure.h) định nghĩa DDR4, thanh ghi và RAB.
- [source/kernel.c](source/kernel.c) tính tích vô hướng cho từng cột. [source/data_type.c](source/data_type.c) chuyển đổi FP32 và BF16.
- [source/file_io.c](source/file_io.c) đọc, ghi file hex. [source/store.c](source/store.c) ghi Y vào RAB.
- [test/main.c](test/main.c) chạy mô phỏng và so sánh golden.

Nếu gặp `Khong mo duoc file`, kiểm tra thư mục làm việc và tên file theo cây trên. Nếu gặp lỗi số lượng giá trị, đối chiếu số dòng dữ liệu với bảng kích thước tensor.

