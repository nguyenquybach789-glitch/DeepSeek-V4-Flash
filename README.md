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

- [include/config.h](include/config.h) chứa kích thước tensor. [include/data_structure.h](include/data_structure.h) định nghĩa đầu vào A, thanh ghi và RAB.
- [source/kernel.c](source/kernel.c) tính tích vô hướng cho từng cột. [source/data_type.c](source/data_type.c) chuyển đổi FP32 và BF16.
- [source/file_io.c](source/file_io.c) đọc, ghi file hex. [source/load.c](source/load.c) nạp A và X vào thanh ghi. [source/store.c](source/store.c) ghi Y vào RAB.
- [test/main.c](test/main.c) chạy mô phỏng và so sánh golden.

Nếu gặp `Khong mo duoc file`, kiểm tra thư mục làm việc và tên file theo cây trên. Nếu gặp lỗi số lượng giá trị, đối chiếu số dòng dữ liệu với bảng kích thước tensor.


## Bộ nhớ của khối Matmul

File hệ số cung cấp trực tiếp `A.A_l[256][4]` FP32. Mỗi token đọc `RAB.i_x[t]` BF16, nhân cộng trong FP32 rồi ghi kết quả BF16 vào `RAB.i_x_A[t]`. Cả hai kernel và phần kiểm tra golden dùng chung vùng kết quả này. RMSNorm có thể đọc Y từ đó.

RAB mô phỏng giữ X (8 MiB) và Y (2 MiB) cho cả layer. Dung lượng này tách riêng với bộ đệm tile. Mô hình chỉ tính giao tiếp tại khối Matmul, không tính lưu lượng DRAM của khối trước hay sau.

## Tiling và chi phí truyền dữ liệu

Chạy từ thư mục dự án. Trên Linux/macOS thay `.\make.bat` bằng `make`.

| Lệnh | Kết quả |
|---|---|
| `.\make.bat tiles` | So sánh các cấu hình trong `configs[]` ở [test/main.c](test/main.c) |
| `.\make.bat tile T=4 K=2 D=128` | Tính riêng cấu hình dùng trong ví dụ bên dưới |
| `.\make.bat tiles-detail` | Xem 20 cột chi tiết và kết quả riêng từng layer |

Mỗi dòng `{"Ts4_Tk2_Td128", 4, 2, 128}` khai báo tên, Ts, Tk và Td. Chương trình lấy số liệu **một layer** từ layer 00 vì cả 5 layer có cùng kích thước. Riêng cột **Verify** tổng hợp cả 5 layer.

### Ký hiệu và số nhóm

Theo [include/config.h](include/config.h), mỗi layer có S = 256 token, H = 4 kênh và D = 4096 cột. Một phần tử A là FP32 (4 byte). X và Y là BF16 (2 byte).

| Tham số | Ý nghĩa | Số nhóm |
|---|---|---|
| Ts (`T`) | Số token nạp cùng lúc, từ 1 đến S | p = ⌈S / Ts⌉ |
| Tk (`K`) | Số kênh cộng dồn mỗi lượt, từ 1 đến H | q = ⌈H / Tk⌉ |
| Td (`D` trên dòng lệnh) | Số cột tính mỗi lượt, từ 1 đến D | r = ⌈D / Td⌉ |

Dấu ⌈ ⌉ nghĩa là làm tròn lên để tính cả nhóm cuối. Trong công thức, D luôn là chiều rộng đầy đủ 4096, còn Td là chiều rộng tile.

[run_matmul_tiled](source/tiling.c) nạp đủ A và X cho một nhóm Ts, dùng lại A cho mọi nhóm cột (`reuse`) rồi ghi Y về RAB một lần. Có hai nhánh tính:

- **Nguyên khối** khi Tk = H và Td = D. Mỗi lần gọi `kernel_matmul_block` xử lý cả nhóm Ts token.
- **Chia tile** trong các trường hợp còn lại. Mỗi lần gọi `kernel_accum_tile` xử lý một token, một nhóm kênh và một nhóm cột. Tổng FP32 được giữ qua q lượt rồi mới làm tròn về BF16.

### Công thức cho 10 cột trong bảng

| Cột | Công thức hoặc quy tắc |
|---|---|
| Ts × Tk × Td | Ba kích thước lấy từ cấu hình đang chạy |
| SRAM KiB | (B_A + B_X + B_Y + B_sum) / 1024, với các bộ đệm tính bên dưới |
| FP32 Ops | 2 × S × H × D = 8.388.608. Mỗi MAC gồm một nhân và một cộng, kể cả lần cộng đầu với 0 |
| Compute | Nguyên khối dùng p. Chia tile dùng S × q × r vì kernel chạy riêng từng token |
| ReadCall | p lần đọc A + p lần đọc X = 2p |
| WrCall | p lần ghi Y |
| Rd MiB | (4 × S × H + 2 × S × H × D) / 2²⁰ = 8,00390625 MiB, gồm A và X |
| Wr MiB | 2 × S × D / 2²⁰ = 2 MiB, ghi Y vào RAB |
| Tot MiB | (bytes_read + bytes_write) / 2²⁰ = 10,00390625 MiB, cộng trước khi làm tròn |
| Verify | EXACT nếu cả 5 layer khớp từng bit và đạt kiểm thử. PASS nếu tất cả đạt nhưng có lệch bit. FAIL nếu có layer không đạt [tiêu chí golden](#đọc-kết-quả-verify) |

**SRAM KiB** đo dung lượng các buffer cấp phát đồng thời. Dùng kích thước tile tối đa ngay cả khi nhóm cuối nhỏ hơn.

| Buffer | Số byte cấp phát | Với H = 4, D = 4096 |
|---|---|---:|
| B_A, hệ số FP32 | 4 × Ts × H | 16 × Ts |
| B_X, dữ liệu BF16 | 2 × Ts × H × D | 32.768 × Ts |
| B_Y, kết quả BF16 | 2 × Ts × D | 8.192 × Ts |
| B_sum, tổng FP32 | 0 khi nguyên khối, 4 × Td khi chia tile | 0 hoặc 4 × Td |

Do đó **SRAM KiB = (40.976 × Ts + B_sum) / 1024**. Nhánh chia tile dùng chung một vùng tổng cho lần lượt từng token. Nhánh nguyên khối dùng biến tổng vô hướng. Thống kê loại trừ thanh ghi vô hướng, RAB và bộ nhớ kiểm thử.

### Ví dụ tính tay với Ts = 4, Tk = 2, Td = 128

Có p = ⌈256/4⌉ = 64 nhóm token, q = ⌈4/2⌉ = 2 nhóm kênh và r = ⌈4096/128⌉ = 32 nhóm cột. Đây là nhánh chia tile.

| Cột | Phép tính | Giá trị trên terminal |
|---|---|---:|
| SRAM KiB | (40.976 × 4 + 4 × 128) / 1024 = 160,5625 | 160.56 |
| FP32 Ops | 2 × 256 × 4 × 4096 | 8388608 |
| Compute | 256 × 2 × 32 | 16384 |
| ReadCall | 2 × 64 | 128 |
| WrCall | 64 | 64 |
| Rd MiB | (4.096 + 8.388.608) / 1.048.576 | 8.0039 |
| Wr MiB | 2.097.152 / 1.048.576 | 2.0000 |
| Tot MiB | 10.489.856 / 1.048.576 | 10.0039 |

**Vì sao tăng Ts làm giảm ReadCall nhưng Compute vẫn giữ nguyên?** Với Tk = 2 và Td = 128, tăng Ts từ 1 lên 4 giảm số nhóm đọc từ 256 xuống 64. Mỗi token vẫn cần 2 × 32 = 64 lần tính. Tổng vẫn là 256 × 64 = 16.384 lần. Với cấu hình nguyên khối 1 × 4 × 4096, mỗi nhóm chỉ gọi kernel một lần, nên Compute = 256 và SRAM = 40.976 / 1024 ≈ 40,02 KiB.

### Đối chiếu bảng chi tiết

- Mỗi lần đọc A, đọc X và ghi Y lần lượt truyền 4 × s × H, 2 × s × H × D và 2 × s × D byte. Với s là số token thực tế của nhóm, nhóm cuối chỉ truyền phần còn lại.
- MAC mỗi lần tính bằng s × H × D khi nguyên khối hoặc k × d khi chia tile. k và d là số kênh và số cột thực tế. Ví dụ `T=3 K=3 D=100` có tile cuối gồm 1 kênh và 96 cột, nên lần cuối tính 96 MAC.
- Tổng MAC = MUL = ADD = S × H × D = 4.194.304. Cast = S × H × D + S × D = 5.242.880 lần chuyển kiểu, gồm X sang FP32 và Y sang BF16.
- Bảng chi tiết dùng MB thập phân (10⁶ byte). Bảng mặc định dùng MiB (2²⁰ byte). Cùng 10.489.856 byte được hiển thị là 10,489856 MB hoặc 10,0039 MiB.
- DMA được mô phỏng bằng `memcpy`. Số lần gọi hàm và số byte hữu ích chưa phản ánh số chu kỳ, burst hay băng thông phần cứng.
