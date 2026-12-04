# BÁO CÁO XÁC MINH MÔI TRÙNG PYTHON VÀ JUPYTER KERNEL

Dự án: BTL Học Máy - Dự đoán bệnh tim mạch (Framingham Heart Study)  
Thành viên: TV2 - Mốc 2  
Ngày kiểm tra: 2026-12-04

---

## 1. Môi trường ảo (.venv)

| Thành phần | Đường dẫn |
|---|---|
| Thư mục .venv | `C:\Users\HI TCC\Downloads\BTLHocMay\03_SourceCode\.venv` |
| Python executable | `C:\Users\HI TCC\Downloads\BTLHocMay\03_SourceCode\.venv\Scripts\python.exe` |
| Jupyter executable | `C:\Users\HI TCC\Downloads\BTLHocMay\03_SourceCode\.venv\Scripts\jupyter.exe` |

Không tạo virtual environment mới — sử dụng `.venv` hiện tại (không bị hỏng).

---

## 2. Phiên bản Python

```
Python 3.11.9
```

Python 3.11.9 được hỗ trợ tốt bởi scikit-learn 1.5.2 và tất cả các gói trong `requirements.txt`. Không cần thay đổi phiên bản Python.

---

## 3. Các gói đã cài đặt (pip freeze)

Lệnh thực thi:

```cmd
"C:\Users\HI TCC\Downloads\BTLHocMay\03_SourceCode\.venv\Scripts\python.exe" -m pip freeze
```

Kết quả thực tế (các gói liên quan):

| Gói | Phiên bản | Yêu cầu requirements.txt | Trạng thái |
|---|---|---|---|
| scikit-learn | 1.5.2 | scikit-learn==1.5.2 | ✓ Đúng |
| joblib | 1.4.2 | joblib==1.4.2 | ✓ Đúng |
| numpy | 1.26.4 | numpy==1.26.4 | ✓ Đúng |
| pandas | 2.2.3 | pandas==2.2.3 | ✓ Đúng |
| scipy | 1.14.1 | scipy==1.14.1 | ✓ Đúng |
| matplotlib | 3.9.2 | matplotlib==3.9.2 | ✓ Đúng |
| seaborn | 0.13.2 | seaborn==0.13.2 | ✓ Đúng |
| ipykernel | 7.4.0 | — | ✓ Đã cài |
| jupyter | — | jupyter==1.1.1 | Đã cài (không có `__version__`) |

**imbalanced-learn**: Chưa cài đặt (không bắt buộc theo requirements.txt, không dùng trong mã nguồn hiện tại).

---

## 4. Kiểm tra xung đột phụ thuộc (pip check)

Lệnh thực thi:

```cmd
"C:\Users\HI TCC\Downloads\BTLHocMay\03_SourceCode\.venv\Scripts\python.exe" -m pip check
```

Kết quả thực tế:

```
No broken requirements found.
```

Không có xung đột phụ thuộc nào.

---

## 5. Kiểm tra nhập khẩu các thư viện

Lệnh thực thi:

```cmd
"C:\Users\HI TCC\Downloads\BTLHocMay\03_SourceCode\.venv\Scripts\python.exe" -c "import sklearn, joblib, numpy, pandas, scipy, matplotlib, seaborn, ipykernel; print('sklearn', sklearn.__version__); print('joblib', joblib.__version__); print('numpy', numpy.__version__); print('pandas', pandas.__version__); print('scipy', scipy.__version__); print('matplotlib', matplotlib.__version__); print('seaborn', seaborn.__version__); print('ipykernel', ipykernel.__version__); print('ALL IMPORTS OK')"
```

Kết quả thực tế:

```
sklearn 1.5.2
joblib 1.4.2
numpy 1.26.4
pandas 2.2.3
scipy 1.14.1
matplotlib 3.9.2
seaborn 0.13.2
ipykernel 7.4.0
ALL IMPORTS OK
```

Tất cả thư viện cần thiết nhập khẩu thành công.

---

## 6. Kiểm tra vẽ biểu đồ matplotlib

Lệnh thực thi (dùng backend Agg, không cần cửa sổ hiển thị):

```cmd
"C:\Users\HI TCC\Downloads\BTLHocMay\03_SourceCode\.venv\Scripts\python.exe" -c "import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; import numpy as np; x = np.linspace(0, 10, 100); plt.plot(x, np.sin(x)); plt.title('Test Plot'); plt.savefig(r'C:\Temp\test_plot.png'); print('matplotlib plot saved OK')"
```

Kết quả thực tế:

```
matplotlib plot saved OK
```

---

## 7. Đăng ký Jupyter kernel

Lệnh thực thi:

```cmd
"C:\Users\HI TCC\Downloads\BTLHocMay\03_SourceCode\.venv\Scripts\python.exe" -m ipykernel install --user --name "BTLHocMay-TV2-Python" --display-name "BTLHocMay-TV2-Python"
```

Kết quả thực tế:

```
Installed kernelspec BTLHocMay-TV2-Python in C:\Users\HI TCC\AppData\Roaming\jupyter\kernels\btlhocmay-tv2-python
```

### Danh sách kernel hiện có

Lệnh thực thi:

```cmd
"C:\Users\HI TCC\Downloads\BTLHocMay\03_SourceCode\.venv\Scripts\jupyter.exe" kernelspec list
```

Kết quả thực tế:

```
Available kernels:
  python3                 C:\Users\HI TCC\Downloads\BTLHocMay\03_SourceCode\.venv\share\jupyter\kernels\python3
  btl-hocmay              C:\Users\HI TCC\AppData\Roaming\jupyter\kernels\btl-hocmay
  btlhocmay-tv2-python    C:\Users\HI TCC\AppData\Roaming\jupyter\kernels\btlhocmay-tv2-python
  ml-env                  C:\Users\HI TCC\AppData\Roaming\jupyter\kernels\ml-env
  ml-lab02                C:\Users\HI TCC\AppData\Roaming\jupyter\kernels\ml-lab02
```

Kernel `btlhocmay-tv2-python` (display name: `BTLHocMay-TV2-Python`) đã được đăng ký thành công.

### Nội dung kernel.json

`C:\Users\HI TCC\AppData\Roaming\jupyter\kernels\btlhocmay-tv2-python\kernel.json`:

```json
{
  "argv": [
   "C:\\Users\\HI TCC\\Downloads\\BTLHocMay\\03_SourceCode\\.venv\\Scripts\\python.exe",
   "-Xfrozen_modules=off",
   "-m",
   "ipykernel_launcher",
   "-f",
   "{connection_file}"
  ],
  "display_name": "BTLHocMay-TV2-Python",
  "language": "python",
  "metadata": {
   "debugger": true,
   "supported_encryption": [
    "curve"
   ]
  },
  "kernel_protocol_version": "5.5"
}
```

Kernel trỏ chính xác đến `03_SourceCode\.venv\Scripts\python.exe` — cùng trình thông dịch dùng cho kiểm tra môi trường.

---

## 8. Kết quả xác minh tổng hợp

| Mục tiêu | Kết quả |
|---|---|
| scikit-learn == 1.5.2 | ✓ PASS |
| joblib tương thích | ✓ PASS (1.4.2) |
| numpy/scipy tương thích | ✓ PASS (1.26.4 / 1.14.1) |
| pandas/matplotlib tương thích | ✓ PASS (2.2.3 / 3.9.2) |
| ipykernel đã cài | ✓ PASS (7.4.0) |
| notebook dependencies | ✓ PASS |
| pip check không lỗi | ✓ PASS |
| Kernel `BTLHocMay-TV2-Python` đã đăng ký | ✓ PASS |
| Kernel trỏ về venv Python | ✓ PASS |
| Matplotlib vẽ biểu đồ OK | ✓ PASS |
| Tất cả import OK | ✓ PASS |

---

## 9. Lệnh chạy thử notebook với kernel mới

Trong VS Code, mở file `03_SourceCode\notebooks\02_Modeling_Evaluation.ipynb` và chọn kernel `BTLHocMay-TV2-Python` từ bộ chọn kernel ở góc trên bên phải. Notebook sẽ thực thi bằng trình thông dịch:

```
C:\Users\HI TCC\Downloads\BTLHocMay\03_SourceCode\.venv\Scripts\python.exe
```

---

## 10. Ghi chú

- Không tạo virtual environment mới (`.venv` hiện tại hoạt động ổn định).
- Không thay đổi `requirements.txt` (tất cả phiên bản đã khớp).
- Không chạm tới kết quả mô hình, file CSV, hoặc file pickle hiện có.
- Kernel đã được đăng ký ở mức user (`--user`), có thể chọn từ VS Code / Jupyter Notebook / JupyterLab.
