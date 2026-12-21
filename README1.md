# Matmul A × X theo token (khối Hyperconnection)

Module này tính `Y = A × X` cho từng token rồi ghi kết quả ra file.

- `X` là dữ liệu bf16 shape `(1, 256, 4, 4096)`, đọc từ `data/layer 00/in_x.txt`.
- `A` là dữ liệu float32 shape `(1, 256, 4)`, đọc từ `data/layer 00/attn_hc_pre_pre.txt`. Mỗi token có 4 hệ số A riêng.
- `Y` là dữ liệu bf16 shape `(1, 256, 4096)`, ghi ra `data/out_y.txt`.

Module này không có LOAD như phần cứng. Chương trình đọc file vào `DDR4`, sau đó với mỗi token sẽ copy A và X vào thanh ghi, tính matmul rồi lưu vào RAB.

Luồng dữ liệu cho một token:

```
DDR4.A[t]  ──memcpy──▶  REG.A_l
DDR4.i_x[t] ──memcpy──▶  REG.x_i
                          │ matmul_A_X(&REG)
                          ▼
                       REG.y_l  ──store_lc_o_y──▶  RAB.o_y[0]  ──memcpy──▶  Y_all[t]
```

---

## 1. Cấu trúc thư mục

```
<thư-mục-gốc>/
├── Makefile
├── README.md
├── .gitignore               bỏ qua *.exe và data/out_y.txt
├── data/
│   ├── in_x.txt             đầu vào X (bf16, 4194304 giá trị)
│   ├── attn_hc_pre_pre.txt  đầu vào A (float32 hex, 1024 giá trị)
│   └── out_y.txt            kết quả Y, sinh ra khi chạy (không nằm trong git)
├── include/
│   ├── config.h             N_HC, D_MODEL, N_TOKEN, RAB_TOKENS
│   ├── data_type.h          kiểu bf16 và hai hàm chuyển đổi
│   ├── data_structure.h     DDR4_format, RAB_format, registers_format
│   ├── file_io.h            đọc và ghi file hex
│   ├── kernel.h             matmul_A_X
│   └── store.h              store_lc_o_y
├── source/
│   ├── data_type.c
│   ├── file_io.c
│   ├── kernel.c
│   └── store.c
└── test/
    └── main.c               vòng lặp qua 256 token
```

---

## 2. Chuẩn bị môi trường

Cần `gcc` và `make` (hoặc `mingw32-make` trên Windows). Kiểm tra:

```powershell
gcc --version
mingw32-make --version
```

Trên Linux/macOS dùng `gcc --version` và `make --version`.

---

## 3. Biên dịch và chạy

Chạy từ thư mục gốc, nơi có `Makefile`:

```powershell
mingw32-make run
```

```sh
make run
```

Chương trình in:

```
Da tinh Y cho 256 token, ghi ra data/out_y.txt
Token 0, 4 gia tri dau: -0.429688 -0.079590 0.404297 0.652344
```

Và tạo file `data/out_y.txt` với 1048576 giá trị bf16.

Có thể truyền đường dẫn khác bằng tham số dòng lệnh:

```sh
./test/app.exe <file_X> <file_A> <file_out>
```

Nếu không truyền, chương trình dùng đường dẫn mặc định trong `test/main.c`. Phải chạy từ thư mục gốc để đường dẫn `data/...` đúng.

---

## 4. Định dạng file

Cả hai file đầu vào đều dạng văn bản, mỗi dòng một giá trị hex, row-major:

- Dòng bắt đầu bằng `//` là chú thích, chương trình bỏ qua.
- `in_x.txt`: mỗi dòng 4 chữ số hex, là 16 bit của bf16. Thứ tự là token, rồi hàng `i` của X, rồi cột `j`.
- `attn_hc_pre_pre.txt`: mỗi dòng 8 chữ số hex, là 32 bit của float32. Thứ tự là token, rồi `i` (4 giá trị cho mỗi token).
- `out_y.txt` có cùng định dạng với `in_x.txt`, nên có thể đưa lại làm đầu vào.

Đọc sai số lượng giá trị (thiếu hoặc thừa), hoặc có giá trị hex không hợp lệ, chương trình sẽ báo lỗi và thoát.

---

## 5. Đọc hiểu code

### 5.1. `include/config.h`

- `N_HC = 4`: số hàng của X, và số hệ số của A cho mỗi token.
- `D_MODEL = 4096`: số cột của X, và độ dài của Y.
- `N_TOKEN = 256`: số token trong file.
- `RAB_TOKENS = 1`: số hàng của bộ nhớ đệm RAB.

### 5.2. `include/data_type.h`, `source/data_type.c`

bf16 là `uint16_t` gói trong struct `bf16`:

- `bf16_to_fp32`: đổi chính xác, thêm 16 bit 0 ở phần thấp.
- `fp32_to_bf16`: làm tròn gần nhất, hòa chọn chẵn (RNE).

### 5.3. `include/file_io.h`, `source/file_io.c`

- `read_bf16_file`: đọc đúng `count` giá trị bf16 hex vào mảng.
- `read_f32_hex_file`: đọc đúng `count` giá trị float32 hex. Các giá trị được copy bit bằng `memcpy`, không ép kiểu con trỏ.
- `write_bf16_file`: ghi giá trị bf16 ra file hex, kèm một dòng tiêu đề.

Các hàm đọc đều kiểm tra số lượng, nên nếu file thiếu hoặc thừa dữ liệu thì không chạy tiếp.

### 5.4. `include/data_structure.h`

```c
typedef struct {
    bf16  i_x[N_TOKEN][N_HC][D_MODEL];   /* X toàn bộ, bf16 */
    float A[N_TOKEN][N_HC];              /* A toàn bộ, fp32 */
} DDR4_format;

typedef struct {
    bf16 o_y[RAB_TOKENS][D_MODEL];       /* kết quả Y của một token */
} RAB_format;

typedef struct {
    float A_l[N_HC];                     /* A của một token */
    bf16  x_i[N_HC][D_MODEL];            /* X của một token */
    bf16  y_l[D_MODEL];                  /* Y của một token */
} registers_format;
```

### 5.5. `source/kernel.c`: phép nhân

```c
void matmul_A_X(registers_format *reg) {
    for (int j = 0; j < D_MODEL; j++) {
        float sum = 0.0f;
        for (int i = 0; i < N_HC; i++)
            sum += reg->A_l[i] * bf16_to_fp32(reg->x_i[i][j]);
        reg->y_l[j] = fp32_to_bf16(sum);
    }
}
```

`Y[j] = sum_i A[i] * X[i][j]`, tích lũy bằng fp32 rồi làm tròn RNE về bf16.

### 5.6. `source/store.c`

`store_lc_o_y` copy `regs->y_l` vào `RAB->o_y[token_id]`.

### 5.7. `test/main.c`

1. Đọc `in_x.txt` vào `DDR4.i_x` và `attn_hc_pre_pre.txt` vào `DDR4.A`.
2. Với mỗi token `t` từ 0 đến 255:
   - copy `DDR4.A[t]` vào `REG.A_l`, copy `DDR4.i_x[t]` vào `REG.x_i`;
   - gọi `matmul_A_X`, rồi `store_lc_o_y` vào RAB;
   - copy kết quả từ RAB vào `Y_all[t]`.
3. Ghi `Y_all` ra `out_y.txt`.

---

## 6. Kiểm tra kết quả

Có thể kiểm tra bằng Python. Mô phỏng lại đúng thứ tự phép tính: cộng dồn trong fp32 theo `i = 0..3`, rồi làm tròn RNE về bf16. Với dữ liệu mẫu, kết quả C và Python khớp 100% (0 sai khác trên 1048576 giá trị).

Lưu ý: trong `attn_hc_pre_pre.txt`, hầu hết giá trị A xấp xỉ 1.0 (`3f800008`), nên Y gần bằng tổng các hàng X của token đó.

---

## 7. Xử lý lỗi thường gặp

| Hiện tượng | Nguyên nhân và cách sửa |
|---|---|
| `Khong mo duoc file: data/layer 00/in_x.txt` | Chạy sai thư mục. Chạy lệnh từ thư mục có `Makefile`, hoặc truyền đường dẫn đúng bằng tham số. |
| `can dung 4194304 gia tri, file co it hon` | File `in_x.txt` bị thiếu dữ liệu, thường do tải về không đủ hoặc bị cắt. Tải lại file. |
| `gia tri khong hop le` | Có ký tự không phải hex trong file. Mở file bằng trình soạn thảo văn bản và kiểm tra. |
| `error: ... [-Werror=...]` | Có cảnh báo của trình biên dịch. Sửa theo dòng cảnh báo rồi build lại. |
| Bộ nhớ không đủ | Các mảng `static` lớn khoảng 24 MB. Nếu máy quá yếu, giảm `N_TOKEN` để thử. |

---

## 8. Ghi chú

- `data/layer 00/in_x.txt` có kích thước khoảng 20 MB. Nếu đưa lên git, nên dùng Git LFS hoặc để riêng.
- Khi chạy từ thư mục gốc, dùng `.\make.bat verify` để so Y với `attn.hc_pre.y.txt` trên 5 layer theo README.md. Layer 00 dùng in_x.txt, các layer sau dùng out.txt của layer trước. Mã thoát của app là 0 khi đạt, 1 khi sai số vượt ngưỡng hoặc có NaN/Inf, 2 khi lỗi đọc file.
