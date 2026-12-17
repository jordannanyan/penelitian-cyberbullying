"""
Modul pra pemrosesan teks (Bab III - Preprocessing Teks).

Tahapan sesuai proposal:
  1. Case folding & pembersihan teks
     - hapus penanda anonimisasi (USER, URL, RT), tautan, mention, entitas HTML, emoji,
       angka, tanda baca, spasi berlebih
     - samaran kata dipulihkan lebih dulu: "g0bl0k" -> "goblok", "anj*ng" -> "anjing"
     - tanda # dibuang tetapi isi tagar disimpan sebagai satu kata ("#PlongaPlongo" -> "tagarplongaplongo")
     - huruf berulang dipendekkan: "goblooook" -> "goblok"
  2. Normalisasi kata tidak baku (slang/alay -> baku)
     Urutan kamus: kamus_tambahan.csv (diperiksa manual) > kamus alay Ibrohim & Budi (2019)
     > colloquial lexicon Salsabila dkk. (2018, dipakai padanan yang paling sering)
     - hasil normalisasi yang masih tidak baku dinormalisasi lagi ("klo" -> "kalo" -> "kalau")
     - singkatan lembaga (PKI, DPR, TNI, ...) TIDAK dipanjangkan, karena pemanjangan memecahnya
       menjadi kata umum ("partai", "indonesia") yang muncul di kedua kelas
  3. Tokenisasi
  4. Stopword removal (Sastrawi); kata negasi dan kata ganti sasaran (kamu, dia, mereka, ...)
     dipertahankan karena menunjukkan penyangkalan dan sasaran serangan
  5. Stemming (Sastrawi, algoritma Nazief-Adriani); kata kasar tidak di-stem
     karena stemming merusaknya ("pengecut" -> "kecut")

Tiap perbaikan dapat dimatikan lewat argumen Preprocessor(...) untuk uji ablasi (notebook 03_Uji_Ablasi.ipynb).
"""
import csv
import html
import json
import re
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import pandas as pd
import Sastrawi
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

DIR = Path(__file__).resolve().parent
_IBROHIM = DIR / "data_mentah" / "ilhamfp31_indonesian-abusive-and-hate-speech-twitter-text"
KAMUS_ALAY = _IBROHIM / "new_kamusalay.csv"
LEKSIKON_KASAR = _IBROHIM / "abusive.csv"
KAMUS_KOLOKIAL = DIR / "data_mentah" / "hushian_cyberbullying-dataset-with-slang" / "colloquial-indonesian-lexicon.csv"
KAMUS_TAMBAHAN = DIR / "kamus" / "kamus_tambahan.csv"
CACHE_STEM = DIR / "cache_stem.json"   # hasil stemming disimpan agar proses berikutnya lebih cepat

KATA_NEGASI = {"tidak", "bukan", "belum", "jangan", "tanpa", "tak"}
KATA_SASARAN = {"anda", "dia", "kamu", "mereka", "kalian", "ia"}

_RE_PENANDA = re.compile(r"\b(USER|URL|RT)\b")
_RE_URL = re.compile(r"https?://\S+|www\.\S+|\S+\.(com|id|co|net|org)\b\S*")
_RE_MENTION = re.compile(r"(?<!\w)@\w+")
_RE_HASHTAG = re.compile(r"#\w+")
_RE_ULANG2 = re.compile(r"\b([a-z]{2,})2(an|nya|in|ku|mu)?\b")  # "teman2nya" -> "teman temannya"
_RE_NON_HURUF = re.compile(r"[^a-z\s]")
_RE_HURUF_BERULANG = re.compile(r"([a-z])\1{2,}")
_RE_SPASI = re.compile(r"\s+")
_RE_SAMARAN = re.compile(r"(?<!\w)[a-z]+[*@$!#.]+[a-z]+(?!\w)")
_RE_LEET = re.compile(r"\b(?=[a-z0-9]*[a-z][0-9][a-z])[a-z0-9]{4,}\b")
_LEET = str.maketrans("0134579", "oieasrg".replace("r", "t"))


def _kamus_csv(path) -> dict:
    with open(path, encoding="utf-8") as f:
        return {r["tidak_baku"]: r["baku"] for r in csv.DictReader(f)}


def _singkatan(k: str, v: str) -> bool:
    """True bila v adalah kepanjangan lembaga/istilah dari k (mis. pki -> partai komunis indonesia)."""
    kata = v.split()
    if len(kata) < 2 or {"tidak", "tak", "enggak", "di", "ke", "ya", "apa"} & set(kata):
        return False
    it = iter(v.replace(" ", ""))
    return len(k) <= 12 and all(c in it for c in k) and len(k) < len(v.replace(" ", "")) * 0.7


def case_folding(teks: str) -> str:
    teks = html.unescape(str(teks))
    return _RE_PENANDA.sub(" ", teks).lower()


_pekerja = None


def _stem_potongan(daftar):
    global _pekerja
    if _pekerja is None:
        _pekerja = StemmerFactory().create_stemmer()
    return {k: _pekerja.stem(k) for k in daftar}


class Preprocessor:
    def __init__(self, kamus_baru=True, singkatan_utuh=True, samaran=True, sasaran=True,
                 lindungi_kasar=True, tagar=True, normalisasi=True):
        self.kamus_baru, self.samaran, self.tagar, self.normalisasi = kamus_baru, samaran, tagar, normalisasi
        alay = pd.read_csv(KAMUS_ALAY, header=None, names=["a", "b"], encoding="latin-1").astype(str)
        alay = dict(zip(alay.a.str.strip(), alay.b.str.strip()))
        kol = pd.read_csv(KAMUS_KOLOKIAL, usecols=["slang", "formal"]).astype(str)
        if kamus_baru:
            kol = kol.groupby("slang")["formal"].agg(lambda s: s.mode()[0]).to_dict()
            kamus = {**kol, **alay}
        else:
            kamus = {**alay, **dict(zip(kol.slang.str.strip(), kol.formal.str.strip()))}
        kamus = {k: _RE_SPASI.sub(" ", _RE_NON_HURUF.sub(" ", v.lower())).strip() for k, v in kamus.items()}
        kamus = {k: v for k, v in kamus.items() if k and v and v != "nan" and k != v}
        if singkatan_utuh:
            kamus = {k: v for k, v in kamus.items() if not _singkatan(k, v)}
        self.kasar = {b.strip().lower() for b in open(LEKSIKON_KASAR, encoding="latin-1")} - {"abusive", ""}
        self.tambahan = _kamus_csv(KAMUS_TAMBAHAN) if kamus_baru else {}
        kamus.update(self.tambahan)
        self.kamus = kamus
        # kata kasar (baku) yang dilindungi dari stemming
        self.lindung = ({w for w in self.kasar if " " not in w} |
                        {v for v in self.tambahan.values() if " " not in v}) if lindungi_kasar else set()
        kd = Path(Sastrawi.__file__).parent / "Stemmer" / "data" / "kata-dasar.txt"
        self.kata_dasar = set(kd.read_text(encoding="utf-8").split())
        self.dikenal = self.kata_dasar | set(self.kamus) | self.kasar
        sw = set(StopWordRemoverFactory().get_stop_words()) - KATA_NEGASI
        if sasaran:
            sw -= KATA_SASARAN
        if kamus_baru:                      # bentuk yang muncul setelah normalisasi
            sw |= {"nya", "sih", "deh", "dong", "kok", "lah", "nih", "tuh", "kan", "adalah"}
        self.stopwords = sw
        self._stemmer = StemmerFactory().create_stemmer()
        self._stem = json.loads(CACHE_STEM.read_text(encoding="utf-8")) if CACHE_STEM.exists() else {}

    # 1. pembersihan ------------------------------------------------------------------
    def _buka_samaran(self, m):
        """'anj*ng', 'b@ngsat' -> kata kasar, hanya bila cocok dengan tepat satu kata di leksikon."""
        pola = re.compile("[a-z]".join(re.escape(x) for x in re.split(r"[*@$!#.]", m.group(0))))
        cocok = {w for w in self.kasar if pola.fullmatch(w)}
        return cocok.pop() if len(cocok) == 1 else m.group(0)

    def _buka_leet(self, m):
        kata = m.group(0).translate(_LEET)
        return kata if kata in self.dikenal else m.group(0)

    @lru_cache(maxsize=None)
    def _pendekkan(self, kata):
        """Huruf berulang: pilih bentuk yang dikenal kamus; selain itu satu huruf."""
        if not re.search(r"([a-z])\1", kata) or kata in self.dikenal:
            return kata
        dua, satu = re.sub(r"([a-z])\1{2,}", r"\1\1", kata), re.sub(r"([a-z])\1+", r"\1", kata)
        if dua in self.dikenal:
            return dua
        return satu if satu in self.dikenal or _RE_HURUF_BERULANG.search(kata) else kata

    def bersihkan(self, teks: str) -> str:
        teks = _RE_MENTION.sub(" ", _RE_URL.sub(" ", teks))
        if self.tagar:
            teks = re.sub(r"#\w+", lambda m: " tagar" + re.sub(r"[^a-z]", "", m.group(0).translate(_LEET)
                                                               if "3" in m.group(0) else m.group(0)) + " ", teks)
        else:
            teks = _RE_HASHTAG.sub(" ", teks)
        teks = teks.replace("\\n", " ").replace("\\t", " ")
        if self.samaran:
            teks = _RE_LEET.sub(self._buka_leet, _RE_SAMARAN.sub(self._buka_samaran, teks))
        teks = _RE_ULANG2.sub(lambda m: f"{m.group(1)} {m.group(1)}{m.group(2) or ''}", teks)
        teks = _RE_NON_HURUF.sub(" ", teks)
        if self.samaran:
            return " ".join(self._pendekkan(k) for k in teks.split())
        return _RE_SPASI.sub(" ", _RE_HURUF_BERULANG.sub(r"\1", teks)).strip()

    # 2. normalisasi ------------------------------------------------------------------
    @lru_cache(maxsize=None)
    def _baku(self, kata):
        if not self.kamus_baru:
            return self.kamus.get(kata, kata)
        for _ in range(3):                  # ikuti rantai: klo -> kalo -> kalau
            baru = self.kamus.get(kata, kata)
            if kata in self.tambahan or baru == kata:
                return baru
            if " " in baru:
                return " ".join(self.tambahan.get(k, k) for k in baru.split())
            kata = baru
        return kata

    def normalisasikan(self, teks: str) -> str:
        return " ".join(self._baku(k) for k in teks.split())

    # 5. stemming ---------------------------------------------------------------------
    def stem_kata(self, kata: str) -> str:
        if kata in self.lindung or kata.startswith("tagar"):
            return kata
        if kata not in self._stem:
            self._stem[kata] = self._stemmer.stem(kata)
        return self._stem[kata]

    def siapkan_stem(self, semua_teks):
        """Stemming seluruh kata unik secara paralel, lalu simpan; proses berikutnya tinggal memakai hasilnya."""
        kata = {k for t in semua_teks for k in self.normalisasikan(self.bersihkan(case_folding(t))).split()
                if k not in self.stopwords and len(k) > 1 and k not in self.lindung and k not in self._stem}
        kata = sorted(kata)
        if not kata:
            return
        potongan = [kata[i::200] for i in range(200) if kata[i::200]]
        with ProcessPoolExecutor() as ex:
            for hasil in ex.map(_stem_potongan, potongan):
                self._stem.update(hasil)
        self.simpan_cache()

    def simpan_cache(self):
        CACHE_STEM.write_text(json.dumps(self._stem, ensure_ascii=False), encoding="utf-8")

    def proses(self, teks: str) -> dict:
        """Mengembalikan hasil setiap tahap (untuk tabel contoh di laporan)."""
        cf = case_folding(teks)
        bersih = self.bersihkan(cf)
        norm = self.normalisasikan(bersih) if self.normalisasi else bersih
        token = norm.split()
        tanpa_sw = [t for t in token if t not in self.stopwords and len(t) > 1]
        stem = [self.stem_kata(t) for t in tanpa_sw]
        stem = [t for t in stem if t and t not in self.stopwords]
        return {
            "case_folding": cf, "cleaning": bersih, "normalisasi": norm, "tokenisasi": token,
            "stopword_removal": tanpa_sw, "stemming": stem, "teks_bersih": " ".join(stem),
        }
