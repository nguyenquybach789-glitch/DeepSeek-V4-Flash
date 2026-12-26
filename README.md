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
| `.\make.bat tiles` | `make tiles` | So sánh các cấu hình trong `test/main.c` trên 5 layer |
| `.\make.bat tile T=4 K=2 D=128` | `make tile T=4 K=2 D=128` | Kiểm tra một cấu hình |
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

Mỗi dòng chứa một giá trị hex theo thứ tự row-major. Có thể thêm dòng tiêu đề bắt đầu bằng `//`. Chương trình bỏ qua dòng trống và khoảng trắng hai bên. Mỗi giá trị phải có đúng số chữ số hex trong bảng, không kèm `0x` hay ký tự thừa.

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

Với C là giá trị mô phỏng và G là golden, điều kiện vượt dung sai của phần tử i là

```text
abs(C[i] - G[i]) > 0.001 * RMS(G) + 0.015625 * abs(G[i])
```

- **PASS** khi tỷ lệ vượt dung sai ≤ 1%, RMSE/RMS ≤ 0,01 và không có NaN/Inf. Nếu golden toàn 0, kết quả cũng phải toàn 0.
- **BIT-EXACT** khi tất cả các bit đều trùng. MAE và MaxAE lần lượt là sai số tuyệt đối trung bình và lớn nhất.
- Xem [báo cáo mẫu](test/golden_report.txt). Để lưu lần chạy mới, dùng `.\make.bat verify > verify.txt` hoặc `make verify > verify.txt`.

## Tra cứu mã nguồn

- [include/config.h](include/config.h) chứa kích thước tensor. [include/data_structure.h](include/data_structure.h) định nghĩa đầu vào A, thanh ghi và RAB.
- [source/kernel.c](source/kernel.c) tính tích vô hướng cho từng cột. [source/data_type.c](source/data_type.c) chuyển đổi FP32 và BF16.
- [source/file_io.c](source/file_io.c) đọc, ghi file hex. [source/load.c](source/load.c) nạp A và X vào thanh ghi. [source/store.c](source/store.c) ghi Y vào RAB.
- [source/tiling.c](source/tiling.c) thực hiện Load, Compute, Write và cập nhật bộ đếm trong [include/tiling.h](include/tiling.h).
- [include/verify.h](include/verify.h) khai báo các kiểu dữ liệu và hàm kiểm thử. [source/verify.c](source/verify.c) đọc golden, tính RMS của golden một lần mỗi layer và đánh giá sai số.
- [test/main.c](test/main.c) điều khiển mô phỏng và in bảng. Trước mỗi lượt kiểm thử, chương trình điền NaN vào vùng Y để phát hiện phần tử chưa được ghi.

Nếu gặp `Khong mo duoc file`, kiểm tra thư mục làm việc và tên file theo cây trên. Nếu gặp lỗi số lượng giá trị, đối chiếu số dòng dữ liệu với bảng kích thước tensor.


## Bộ nhớ của khối Matmul

File hệ số cung cấp trực tiếp `A.A_l[256][4]` FP32. Mỗi token đọc `RAB.i_x[t]` BF16, nhân cộng trong FP32 rồi ghi kết quả BF16 vào `RAB.i_x_A[t]`. Cả hai kernel và phần kiểm tra golden dùng chung vùng kết quả này. RMSNorm có thể đọc Y từ đó.

RAB mô phỏng giữ X (8 MiB) và Y (2 MiB) cho cả layer. Dung lượng này tách riêng với bộ đệm tile. Mô hình chỉ tính giao tiếp tại khối Matmul, không tính lưu lượng DRAM của khối trước hay sau.

## Tiling và chi phí truyền dữ liệu

Để thay đổi các phương án khảo sát, sửa ba số trong mỗi dòng của `configs[]` tại [test/main.c](test/main.c), lưu file rồi chạy `.\make.bat tiles` trên Windows hoặc `make tiles` trên Linux/macOS. Ví dụ một dòng cấu hình là `{4, 2, 128}`. Tên hiển thị được tạo tự động từ ba số này.

### Cấu hình và số nhóm

Mỗi layer có S = 256 token, H = 4 kênh, D = 4096 cột theo [config.h](include/config.h). Từng token có hệ số A riêng. Khi gọi `make tile`, tham số `D` trên dòng lệnh đặt kích thước Td, còn D trong công thức là chiều rộng toàn bộ vector.

| Tham số | Ý nghĩa | Phạm vi | Số nhóm |
|---|---|---:|---|
| Ts (`T`) | Số token trong một tile | 1–256 | p = ⌈S / Ts⌉ |
| Tk (`K`) | Số kênh nhân cộng mỗi lượt | 1–4 | q = ⌈H / Tk⌉ |
| Td (`D`) | Số cột đầu ra trong một tile | 1–4096 | r = ⌈D / Td⌉ |

Dấu ⌈ ⌉ nghĩa là làm tròn lên. `cfg` quy định kích thước tối đa của các buffer. `cur` chứa kích thước thực của lượt hiện tại, lấy giá trị nhỏ hơn giữa kích thước cấu hình và số phần tử còn lại.

### Luồng xử lý một layer

1. **Load A** một lần cho mỗi nhóm Ts token. Giữ cả H hệ số của mỗi token trong buffer để dùng lại qua tất cả nhóm cột.
2. Với mỗi nhóm Td cột, đặt vùng tích lũy FP32 về 0. Mỗi lượt **Load X** đọc đúng một tile từ RAB. **Compute** cập nhật Ts × Td tổng bằng Tk kênh của tile vừa đọc.
3. Khi đã cộng đủ H kênh, **Write Y** làm tròn RNE một lần về BF16 và ghi tile kết quả vào `RAB.i_x_A`.

Mọi cấu hình dùng chung `kernel_matmul_tile`. Một lần gọi xử lý s × k × d MAC với s, k, d là ba kích thước thực. Các vòng lặp C chỉ mô phỏng khối lượng công việc, không xác định số PE thực thi đồng thời.

| Hàm | Khối lượng mỗi lượt | Lượt mỗi layer |
|---|---|---:|
| `load_a` | 4 × s × H byte FP32 | p |
| `load_x` | 2 × s × k × d byte BF16 | p × q × r |
| `kernel_matmul_tile` | s × k × d MAC | p × q × r |
| `write_y` | 2 × s × d byte BF16 | p × r |

Một lần Load hoặc Write trong bảng là một lần gọi hàm logic. Hàm có thể thực hiện nhiều lệnh `memcpy` để gom các đoạn hàng. Số lần gọi chưa phản ánh số giao dịch bus, số chu kỳ hay độ trễ DMA.

### Công thức cho 10 cột trong bảng

Các bộ đếm chi phí hiển thị cho **một layer**. Vì các layer có cùng kích thước, chỉ cần nhân các tổng công việc và lượng truyền với 5 nếu muốn tính cả bộ. Dung lượng SRAM được dùng lại giữa các layer.

| Cột | Công thức hoặc quy tắc |
|---|---|
| Ts × Tk × Td | Kích thước tile tối đa |
| SRAM KiB | (4 × Ts × H + 2 × Ts × Tk × Td + 6 × Ts × Td) / 1024 |
| FP32 Ops | 2 × S × H × D = 8.388.608, gồm một nhân và một cộng cho mỗi MAC |
| Compute | p × q × r |
| ReadCall | p + p × q × r, gồm các lần đọc A và X |
| WrCall | p × r, mỗi tile Y được ghi một lần |
| Rd MiB | (4 × S × H + 2 × S × H × D) / 2²⁰ = 8,00390625 MiB |
| Wr MiB | 2 × S × D / 2²⁰ = 2 MiB |
| Tot MiB | (bytes_read + bytes_write) / 2²⁰ = 10,00390625 MiB |
| Verify | EXACT khi cả 5 layer đạt và khớp bit, PASS khi tất cả đạt nhưng có lệch bit, FAIL khi có layer không đạt [tiêu chí golden](#đọc-kết-quả-verify) |

Mỗi phần tử X chỉ được đọc một lần, A được giữ lại giữa các tile cột và tổng FP32 nằm trong buffer cho đến khi ghi Y. Do đó thay đổi tile có thể thay đổi số lần gọi trong khi tổng số byte hữu ích giữ nguyên. Mỗi layer có 4.194.304 MAC và 5.242.880 lần chuyển kiểu (S × H × D lần chuyển X sang FP32 và S × D lần chuyển Y sang BF16).

### Ví dụ với Ts = 4, Tk = 2, Td = 128

Chạy `.\make.bat tile T=4 K=2 D=128`. Khi đó p = 64, q = 2 và r = 32. Dung lượng SRAM tính tổng bốn buffer được cấp phát đồng thời theo kích thước tối đa.

| Buffer | Kích thước | Dung lượng |
|---|---|---:|
| A, FP32 | 4 × 4 × 4 byte | 64 B |
| X, BF16 | 4 × 2 × 128 × 2 byte | 2.048 B |
| Accumulator, FP32 | 4 × 128 × 4 byte | 2.048 B |
| Y, BF16 | 4 × 128 × 2 byte | 1.024 B |
| **Tổng** | **5.184 / 1.024** | **5,0625 KiB** |

| Cột | Phép tính | Hiển thị |
|---|---|---:|
| FP32 Ops | 2 × 256 × 4 × 4096 | 8388608 |
| Compute | 64 × 2 × 32 | 4096 |
| ReadCall | 64 + 4096 | 4160 |
| WrCall | 64 × 32 | 2048 |
| Rd MiB | (4.096 + 8.388.608) / 1.048.576 | 8.0039 |
| Wr MiB | 2.097.152 / 1.048.576 | 2.0000 |
| Tot MiB | 10.489.856 / 1.048.576 | 10.0039 |

Để kiểm tra tile biên, chạy `.\make.bat tile T=3 K=3 D=100`. Có 86 × 2 × 41 = 7.052 lần Compute. Lượt cuối xử lý 1 token, 1 kênh và 96 cột, tương ứng 96 MAC. Bộ đếm không tính thêm thao tác trên phần trống của tile.
