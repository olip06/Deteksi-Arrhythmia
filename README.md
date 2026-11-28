step by step to open the program:
1. bikin folder dengan nama deteksi_aritmia
2. masukin semua file .py
3. bikin folder dengan nama models
4. bikin venv (python 3.14 needed)
5. activate venv
6. download semua lib yang ada di requirements (pip install -r requirements.txt) pay attention! r u using CPU/GPU? if CPU,
   ubah kata terakhir jadi cpu. gpu di bawah 13 ->cu128. gpu di atas 13 ->cu130. nanti di streamlit bakal muncul if ure using cpu atau cuda (gpu)
   u can check installation nvidia version: cmd -> nvidia-smi (liat angka di kanan atas tabel)
   check installation cuda using this:
   python -c "import torch; print(torch.__version__, '| CUDA:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-')"
   kalau muncul "true" sudah terinstal
8. pip install wfdb
9. install dataset dr physionet ketik ini: python download_physionet.py --per_class 50 --out_dir dataset
   itu donwload 50 bradi dan 50 taki. ambil format di physionet (.hea) terus ubah ke .txt. kalau mau lebih banyak data bisa diubah angka 50 nya karena
   zip aslinya 2,3 gb agak sayang memori. kalau berhasil download, bakal muncul folder baru secara otomatis bernama dataset
10. make sure there's no error
11. python -m streamlit run app.py
12. Done!
13. Note: buat testing abis training, pake data dari aqil aja
