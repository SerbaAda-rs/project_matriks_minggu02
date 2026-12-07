"""Mesin perhitungan matriks lanjutan untuk App Matriks 2.0:
- Operasi Matriks (Penjumlahan, Pengurangan, Perkalian)
- Invers Matriks (Metode OBE Gauss-Jordan & Metode Adjoin)
- Metode Cramer (Penyelesaian SPL n x n)
- Determinan Matriks (Ekspansi Kofaktor & Sarrus 3x3)
- Transpose Matriks
"""

from backend.engine.obe_elemen import (
    EPSILON,
    format_angka,
    validasi_matriks,
    salin_matriks,
)


def _cek_persegi(A, nama="Matriks"):
    baris = len(A)
    kolom = len(A[0])
    if baris != kolom:
        raise ValueError(f"{nama} harus berupa matriks persegi (baris = kolom), ukuran saat ini {baris}×{kolom}.")
    return baris


def _submatriks(M, hapus_baris, hapus_kolom):
    return [
        [M[i][j] for j in range(len(M)) if j != hapus_kolom]
        for i in range(len(M)) if i != hapus_baris
    ]


def _hitung_det_rekursif(M):
    n = len(M)
    if n == 1:
        return M[0][0]
    if n == 2:
        return M[0][0] * M[1][1] - M[0][1] * M[1][0]
    total = 0.0
    for j in range(n):
        tanda = -1.0 if (j % 2 == 1) else 1.0
        total += tanda * M[0][j] * _hitung_det_rekursif(_submatriks(M, 0, j))
    return total


# ==============================================================================
# 1. OPERASI MATRIKS (PENJUMLAHAN, PENGURANGAN, PERKALIAN)
# ==============================================================================
def hitung_operasi_matriks(matriks_a, matriks_b, jenis):
    A = validasi_matriks(matriks_a)
    B = validasi_matriks(matriks_b)

    rA, cA = len(A), len(A[0])
    rB, cB = len(B), len(B[0])
    langkah = []

    if jenis in ("tambah", "kurang"):
        if rA != rB or cA != cB:
            raise ValueError(
                f"Ordo Matriks A ({rA}×{cA}) dan Matriks B ({rB}×{cB}) harus sama untuk operasi ini."
            )
        simbol = "+" if jenis == "tambah" else "-"
        nama_op = "Penjumlahan" if jenis == "tambah" else "Pengurangan"

        hasil = [[0.0] * cA for _ in range(rA)]
        detail_baris = []
        for i in range(rA):
            baris_ket = []
            for j in range(cA):
                val = A[i][j] + B[i][j] if jenis == "tambah" else A[i][j] - B[i][j]
                if abs(val) < EPSILON:
                    val = 0.0
                hasil[i][j] = val
                baris_ket.append(
                    f"C[{i+1},{j+1}] = {format_angka(A[i][j])} {simbol} ({format_angka(B[i][j])}) = {format_angka(val)}"
                )
            detail_baris.append(" | ".join(baris_ket))

        langkah.append({
            "operasi": f"Validasi Ordo ({rA}×{cA})",
            "keterangan": f"Kedua matriks berukuran sama ({rA}×{cA}), sehingga {nama_op.lower()} elemen seletak dapat dilakukan.",
        })
        langkah.append({
            "operasi": f"Perhitungan Elemen C = A {simbol} B",
            "keterangan": "\n".join(detail_baris),
            "matriks": salin_matriks(hasil),
        })

        return {"hasil": hasil, "langkah": langkah}

    elif jenis == "kali":
        if cA != rB:
            raise ValueError(
                f"Perkalian tidak dapat dilakukan: kolom Matriks A ({cA}) harus sama dengan baris Matriks B ({rB})."
            )

        hasil = [[0.0] * cB for _ in range(rA)]
        detail_elemen = []
        for i in range(rA):
            for j in range(cB):
                suku = []
                total = 0.0
                for k in range(cA):
                    total += A[i][k] * B[k][j]
                    suku.append(f"({format_angka(A[i][k])}×{format_angka(B[k][j])})")
                if abs(total) < EPSILON:
                    total = 0.0
                hasil[i][j] = total
                detail_elemen.append(
                    f"C[{i+1},{j+1}] = {' + '.join(suku)} = {format_angka(total)}"
                )

        langkah.append({
            "operasi": f"Validasi Syarat Perkalian ({rA}×{cA}) · ({rB}×{cB})",
            "keterangan": f"Jumlah kolom A ({cA}) = jumlah baris B ({rB}). Matriks hasil berukuran {rA}×{cB}.",
        })
        langkah.append({
            "operasi": "Perkalian Baris A dengan Kolom B",
            "keterangan": "\n".join(detail_elemen),
            "matriks": salin_matriks(hasil),
        })

        return {"hasil": hasil, "langkah": langkah}

    else:
        raise ValueError("Jenis operasi matriks tidak dikenali (pilih tambah, kurang, atau kali).")


# ==============================================================================
# 2. TRANSPOSE MATRIKS
# ==============================================================================
def hitung_transpose(matriks):
    A = validasi_matriks(matriks)
    baris, kolom = len(A), len(A[0])

    hasil = [[A[i][j] for i in range(baris)] for j in range(kolom)]
    langkah = [
        {
            "operasi": f"Matriks Awal A ({baris}×{kolom})",
            "keterangan": "Setiap baris ke-i pada matriks A akan diubah menjadi kolom ke-i pada matriks Aᵀ.",
            "matriks": salin_matriks(A),
        },
        {
            "operasi": f"Hasil Transpose Aᵀ ({kolom}×{baris})",
            "keterangan": f"Ordo berubah dari {baris}×{kolom} menjadi {kolom}×{baris} dengan menukar posisi indeks (i, j) menjadi (j, i).",
            "matriks": salin_matriks(hasil),
        },
    ]
    return {"hasil": hasil, "langkah": langkah}


# ==============================================================================
# 3. DETERMINAN MATRIKS (KOFAKTOR & SARRUS)
# ==============================================================================
def hitung_determinan(matriks, metode="kofaktor"):
    A = validasi_matriks(matriks)
    n = _cek_persegi(A)
    langkah = []

    if metode == "sarrus":
        if n != 3:
            raise ValueError("Metode Sarrus hanya berlaku khusus untuk matriks persegi ordo 3×3.")
        d1 = A[0][0] * A[1][1] * A[2][2]
        d2 = A[0][1] * A[1][2] * A[2][0]
        d3 = A[0][2] * A[1][0] * A[2][1]
        u1 = A[0][2] * A[1][1] * A[2][0]
        u2 = A[0][0] * A[1][2] * A[2][1]
        u3 = A[0][1] * A[1][0] * A[2][2]

        diag_utama = d1 + d2 + d3
        diag_sekunder = u1 + u2 + u3
        det = diag_utama - diag_sekunder
        if abs(det) < EPSILON:
            det = 0.0

        langkah.append({
            "operasi": "Diagonal Utama (Kiri Atas → Kanan Bawah)",
            "keterangan": (
                f"({format_angka(A[0][0])}·{format_angka(A[1][1])}·{format_angka(A[2][2])}) + "
                f"({format_angka(A[0][1])}·{format_angka(A[1][2])}·{format_angka(A[2][0])}) + "
                f"({format_angka(A[0][2])}·{format_angka(A[1][0])}·{format_angka(A[2][1])}) = "
                f"{format_angka(d1)} + {format_angka(d2)} + {format_angka(d3)} = {format_angka(diag_utama)}"
            ),
        })
        langkah.append({
            "operasi": "Diagonal Sekunder (Kanan Atas → Kiri Bawah)",
            "keterangan": (
                f"({format_angka(A[0][2])}·{format_angka(A[1][1])}·{format_angka(A[2][0])}) + "
                f"({format_angka(A[0][0])}·{format_angka(A[1][2])}·{format_angka(A[2][1])}) + "
                f"({format_angka(A[0][1])}·{format_angka(A[1][0])}·{format_angka(A[2][2])}) = "
                f"{format_angka(u1)} + {format_angka(u2)} + {format_angka(u3)} = {format_angka(diag_sekunder)}"
            ),
        })
        langkah.append({
            "operasi": "Hasil Akhir det(A)",
            "keterangan": f"det(A) = {format_angka(diag_utama)} - ({format_angka(diag_sekunder)}) = {format_angka(det)}",
        })
        return {"determinan": det, "langkah": langkah}

    # Metode Ekspansi Kofaktor Baris Pertama (berlaku semua ordo n x n)
    if n == 1:
        det = A[0][0]
        langkah.append({
            "operasi": "Matriks Ordo 1×1",
            "keterangan": f"det(A) = {format_angka(det)}",
        })
        return {"determinan": det, "langkah": langkah}

    if n == 2:
        ad = A[0][0] * A[1][1]
        bc = A[0][1] * A[1][0]
        det = ad - bc
        if abs(det) < EPSILON:
            det = 0.0
        langkah.append({
            "operasi": "Rumus Determinan 2×2: (a·d) - (b·c)",
            "keterangan": (
                f"({format_angka(A[0][0])} × {format_angka(A[1][1])}) - "
                f"({format_angka(A[0][1])} × {format_angka(A[1][0])}) = "
                f"{format_angka(ad)} - ({format_angka(bc)}) = {format_angka(det)}"
            ),
        })
        return {"determinan": det, "langkah": langkah}

    det = 0.0
    rincian_suku = []
    for j in range(n):
        sub = _submatriks(A, 0, j)
        minor = _hitung_det_rekursif(sub)
        tanda = -1.0 if (j % 2 == 1) else 1.0
        kofaktor = tanda * minor
        kontribusi = A[0][j] * kofaktor
        det += kontribusi

        tanda_str = "+" if tanda > 0 else "-"
        langkah.append({
            "operasi": f"Kofaktor C[1,{j+1}] (Elemen a[1,{j+1}] = {format_angka(A[0][j])})",
            "keterangan": (
                f"Minor M[1,{j+1}] = {format_angka(minor)}, "
                f"C[1,{j+1}] = ({tanda_str}1) × {format_angka(minor)} = {format_angka(kofaktor)}. "
                f"Kontribusi = {format_angka(A[0][j])} × {format_angka(kofaktor)} = {format_angka(kontribusi)}"
            ),
            "matriks": sub,
        })
        rincian_suku.append(format_angka(kontribusi))

    if abs(det) < EPSILON:
        det = 0.0

    langkah.append({
        "operasi": "Penjumlahan Ekspansi Baris 1",
        "keterangan": f"det(A) = {' + '.join(rincian_suku)} = {format_angka(det)}",
    })
    return {"determinan": det, "langkah": langkah}


# ==============================================================================
# 4. INVERS MATRIKS (METODE OBE GAUSS-JORDAN & METODE ADJOIN)
# ==============================================================================
def hitung_invers(matriks, metode="obe"):
    A = validasi_matriks(matriks)
    n = _cek_persegi(A)

    det = _hitung_det_rekursif(A)
    if abs(det) < EPSILON:
        raise ValueError("Matriks bersifat singular (det(A) = 0), sehingga tidak memiliki invers (A⁻¹).")

    if metode == "adjoin":
        langkah = [{
            "operasi": "Hitung Determinan Matriks",
            "keterangan": f"det(A) = {format_angka(det)} ≠ 0 (Matriks memiliki invers).",
        }]

        kofaktor_mat = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for j in range(n):
                if n == 1:
                    minor = 1.0
                else:
                    minor = _hitung_det_rekursif(_submatriks(A, i, j))
                tanda = -1.0 if ((i + j) % 2 == 1) else 1.0
                val = tanda * minor
                kofaktor_mat[i][j] = 0.0 if abs(val) < EPSILON else val

        langkah.append({
            "operasi": "Matriks Kofaktor C",
            "keterangan": "Menghitung kofaktor C[i,j] = (-1)^(i+j) · M[i,j] untuk setiap elemen.",
            "matriks": salin_matriks(kofaktor_mat),
        })

        adjoin_mat = [[kofaktor_mat[i][j] for i in range(n)] for j in range(n)]
        langkah.append({
            "operasi": "Matriks Adjoin Adj(A) = Cᵀ",
            "keterangan": "Mentranspose matriks kofaktor untuk memperoleh matriks adjoin.",
            "matriks": salin_matriks(adjoin_mat),
        })

        invers_mat = [
            [0.0 if abs(adjoin_mat[i][j] / det) < EPSILON else adjoin_mat[i][j] / det for j in range(n)]
            for i in range(n)
        ]
        langkah.append({
            "operasi": f"Invers A⁻¹ = (1 / {format_angka(det)}) · Adj(A)",
            "keterangan": "Membagi seluruh elemen matriks adjoin dengan nilai determinan.",
            "matriks": salin_matriks(invers_mat),
        })

        return {"hasil": invers_mat, "determinan": det, "langkah": langkah}

    # Metode OBE Gauss-Jordan [A | I] -> [I | A^-1]
    aug = [
        A[i][:] + [1.0 if i == j else 0.0 for j in range(n)]
        for i in range(n)
    ]
    langkah = [{
        "operasi": "Bentuk Matriks Diperbesar [A | I]",
        "keterangan": f"det(A) = {format_angka(det)} ≠ 0. Menggabungkan matriks A dengan matriks identitas I ({n}×{n}).",
        "matriks": salin_matriks(aug),
    }]

    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if pivot != col:
            aug[col], aug[pivot] = aug[pivot], aug[col]
            langkah.append({
                "operasi": f"R{col + 1} ↔ R{pivot + 1}",
                "keterangan": "Menukar baris agar elemen pivot tidak nol dan bernilai absolut terbesar.",
                "matriks": salin_matriks(aug),
            })

        nilai_pivot = aug[col][col]
        if abs(nilai_pivot - 1.0) > EPSILON:
            aug[col] = [x / nilai_pivot for x in aug[col]]
            langkah.append({
                "operasi": f"R{col + 1} → R{col + 1} / {format_angka(nilai_pivot)}",
                "keterangan": "Menjadikan elemen pivot utama bernilai 1.",
                "matriks": salin_matriks(aug),
            })

        for r in range(n):
            if r == col:
                continue
            faktor = aug[r][col]
            if abs(faktor) > EPSILON:
                aug[r] = [aug[r][c] - faktor * aug[col][c] for c in range(2 * n)]
                langkah.append({
                    "operasi": f"R{r + 1} → R{r + 1} - ({format_angka(faktor)})R{col + 1}",
                    "keterangan": "Mengubah elemen lain pada kolom pivot menjadi 0.",
                    "matriks": salin_matriks(aug),
                })

    invers_mat = [
        [0.0 if abs(aug[i][n + j]) < EPSILON else aug[i][n + j] for j in range(n)]
        for i in range(n)
    ]
    langkah.append({
        "operasi": "Hasil Akhir [I | A⁻¹]",
        "keterangan": "Sisi kiri telah menjadi matriks identitas I; sisi kanan adalah matriks invers A⁻¹.",
        "matriks": salin_matriks(invers_mat),
    })

    return {"hasil": invers_mat, "determinan": det, "langkah": langkah}


# ==============================================================================
# 5. METODE CRAMER (PENYELESAIAN SPL)
# ==============================================================================
def hitung_cramer(matriks_koef, vektor_konstanta, nama_variabel=None):
    A = validasi_matriks(matriks_koef)
    n = _cek_persegi(A, "Matriks koefisien A")

    if not isinstance(vektor_konstanta, (list, tuple)) or len(vektor_konstanta) != n:
        raise ValueError(f"Jumlah konstanta ruas kanan (b) harus sebanyak {n} elemen.")

    try:
        b = [float(val) for val in vektor_konstanta]
    except (TypeError, ValueError):
        raise ValueError("Semua konstanta ruas kanan (b) harus berupa angka.")

    default_vars = ["x", "y", "z", "w", "v"]
    if not nama_variabel or len(nama_variabel) != n:
        nama_variabel = default_vars[:n] if n <= 5 else [f"x{i+1}" for i in range(n)]

    langkah = []
    det_utama = _hitung_det_rekursif(A)
    if abs(det_utama) < EPSILON:
        det_utama = 0.0

    langkah.append({
        "operasi": "Hitung Determinan Utama (D)",
        "keterangan": f"Determinan dari matriks koefisien A adalah D = {format_angka(det_utama)}.",
        "matriks": salin_matriks(A),
    })

    if abs(det_utama) < EPSILON:
        raise ValueError(
            "Determinan utama D = 0. Aturan Cramer tidak dapat menentukan solusi tunggal (SPL tidak punya solusi atau memiliki banyak solusi)."
        )

    solusi = {}
    det_variabel = {}

    for idx, var in enumerate(nama_variabel):
        Ai = salin_matriks(A)
        for r in range(n):
            Ai[r][idx] = b[r]

        det_i = _hitung_det_rekursif(Ai)
        if abs(det_i) < EPSILON:
            det_i = 0.0

        nilai_var = det_i / det_utama
        if abs(nilai_var) < EPSILON:
            nilai_var = 0.0

        solusi[var] = nilai_var
        det_variabel[f"D_{var}"] = det_i

        langkah.append({
            "operasi": f"Matriks A_{var} & Determinan D_{var}",
            "keterangan": (
                f"Ganti kolom ke-{idx+1} dengan vektor konstanta b. "
                f"Diperoleh D_{var} = {format_angka(det_i)}, sehingga "
                f"{var} = D_{var} / D = {format_angka(det_i)} / {format_angka(det_utama)} = {format_angka(nilai_var)}"
            ),
            "matriks": Ai,
        })

    return {
        "determinan_utama": det_utama,
        "determinan_variabel": det_variabel,
        "variabel": nama_variabel,
        "solusi": solusi,
        "langkah": langkah,
    }


import re
from fractions import Fraction


def format_pecahan(nilai):
    """Konversi angka float/Fraction menjadi pecahan eksak yang rapi (misal 41/73)."""
    if isinstance(nilai, Fraction):
        frac = nilai
    else:
        if abs(float(nilai)) < EPSILON:
            return "0"
        frac = Fraction(float(nilai)).limit_denominator(10000)
    if frac.denominator == 1:
        return str(frac.numerator)
    return f"{frac.numerator}/{frac.denominator}"


def _mat_tambah(A, B, kurang=False):
    if len(A) != len(B) or len(A[0]) != len(B[0]):
        raise ValueError(f"Ordo matriks ({len(A)}×{len(A[0])}) dan ({len(B)}×{len(B[0])}) harus sama.")
    return [
        [A[i][j] - B[i][j] if kurang else A[i][j] + B[i][j] for j in range(len(A[0]))]
        for i in range(len(A))
    ]


def _mat_kali(A, B):
    if len(A[0]) != len(B):
        raise ValueError(f"Kolom matriks kiri ({len(A[0])}) harus sama dengan baris matriks kanan ({len(B)}).")
    return [
        [sum(A[i][k] * B[k][j] for k in range(len(B))) for j in range(len(B[0]))]
        for i in range(len(A))
    ]


def _mat_transpose(A):
    return [[A[i][j] for i in range(len(A))] for j in range(len(A[0]))]


def evaluasi_ekspresi_uas(ekspresi, matriks_dict):
    """Evaluasi ekspresi matriks seperti: C * A, A^T * (A + B), (C * B)^T."""
    expr = ekspresi.strip()
    if not expr:
        raise ValueError("Ekspresi matriks tidak boleh kosong.")

    valid_mats = {}
    for nama, mat in matriks_dict.items():
        if mat:
            valid_mats[nama.upper()] = validasi_matriks(mat)

    langkah = []
    # Tokenisasi sederhana: nama matriks (A/B/C/D), ^T, +, -, *, (, )
    tokens = re.findall(r"[A-Da-d]\^T|\)\^T|[A-Da-d]|\+|\-|\*|\(|\)", expr.replace(" ", ""))
    if "".join(tokens) != expr.replace(" ", ""):
        raise ValueError("Ekspresi mengandung karakter/operator yang tidak didukung. Gunakan A, B, C, +, -, *, ^T, dan tanda kurung.")

    # Ubah ke Reverse Polish Notation (Shunting-Yard) agar urutan kurung & perkalian akurat
    precedence = {"+": 1, "-": 1, "*": 2, "^T": 3}
    output_queue = []
    op_stack = []

    for tok in tokens:
        if re.fullmatch(r"[A-Da-d]\^T", tok):
            output_queue.append(tok[0].upper())
            output_queue.append("^T")
        elif tok == ")^T":
            while op_stack and op_stack[-1] != "(":
                output_queue.append(op_stack.pop())
            if not op_stack:
                raise ValueError("Tanda kurung tutup tidak memiliki pasangan kurung buka.")
            op_stack.pop()
            output_queue.append("^T")
        elif re.fullmatch(r"[A-Da-d]", tok):
            output_queue.append(tok.upper())
        elif tok == "(":
            op_stack.append(tok)
        elif tok == ")":
            while op_stack and op_stack[-1] != "(":
                output_queue.append(op_stack.pop())
            if not op_stack:
                raise ValueError("Tanda kurung tutup tidak memiliki pasangan kurung buka.")
            op_stack.pop()
        elif tok in precedence:
            while op_stack and op_stack[-1] != "(" and precedence.get(op_stack[-1], 0) >= precedence[tok]:
                output_queue.append(op_stack.pop())
            op_stack.append(tok)

    while op_stack:
        top = op_stack.pop()
        if top == "(":
            raise ValueError("Tanda kurung buka tidak ditutup.")
        output_queue.append(top)

    eval_stack = []
    for tok in output_queue:
        if tok in valid_mats:
            eval_stack.append((tok, salin_matriks(valid_mats[tok])))
        elif tok in ("A", "B", "C", "D"):
            raise ValueError(f"Matriks {tok} dipakai di rumus tetapi belum didefinisikan.")
        elif tok == "^T":
            if not eval_stack:
                raise ValueError("Operator ^T membutuhkan matriks di depannya.")
            nama_m, mat_m = eval_stack.pop()
            res_t = _mat_transpose(mat_m)
            label_baru = f"({nama_m})ᵀ" if len(nama_m) > 1 else f"{nama_m}ᵀ"
            langkah.append({
                "operasi": f"Hitung Transpose: {label_baru}",
                "keterangan": f"Menukar baris menjadi kolom dari {nama_m} ({len(mat_m)}×{len(mat_m[0])} → {len(res_t)}×{len(res_t[0])}).",
                "matriks": salin_matriks(res_t),
            })
            eval_stack.append((label_baru, res_t))
        elif tok in ("+", "-", "*"):
            if len(eval_stack) < 2:
                raise ValueError(f"Operator '{tok}' membutuhkan dua matriks.")
            nama_b, mat_b = eval_stack.pop()
            nama_a, mat_a = eval_stack.pop()
            if tok == "+":
                res = _mat_tambah(mat_a, mat_b, kurang=False)
                ket = f"Menjumlahkan elemen seletak {nama_a} + {nama_b}."
            elif tok == "-":
                res = _mat_tambah(mat_a, mat_b, kurang=True)
                ket = f"Mengurangkan elemen seletak {nama_a} - {nama_b}."
            else:
                res = _mat_kali(mat_a, mat_b)
                ket = f"Mengalikan baris {nama_a} ({len(mat_a)}×{len(mat_a[0])}) dengan kolom {nama_b} ({len(mat_b)}×{len(mat_b[0])})."

            label_baru = f"({nama_a} {tok} {nama_b})"
            langkah.append({
                "operasi": f"Operasi {nama_a} {tok} {nama_b}",
                "keterangan": ket,
                "matriks": salin_matriks(res),
            })
            eval_stack.append((label_baru, res))

    if len(eval_stack) != 1:
        raise ValueError("Format ekspresi matriks tidak valid.")

    _, hasil_akhir = eval_stack[0]
    return {"hasil": hasil_akhir, "langkah": langkah}