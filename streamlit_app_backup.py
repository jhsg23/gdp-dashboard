import streamlit as st
import pandas as pd
import math
from pathlib import Path

# Set the title and favicon that appear in the Browser's tab bar
import io
import zipfile
import os
import hmac
import time
import streamlit as st
import pydicom
import numpy as np
from PIL import Image
from pydicom.pixels import apply_modality_lut, apply_voi_lut

st.set_page_config(
    page_title="X-MED Laudos IA",
    page_icon="🩻",
    layout="wide"
)

password = os.environ.get("XMED_ACCESS_PASSWORD", "")

if not password:
    st.error("Configure a senha de acesso no servidor.")
    st.stop()

if not st.session_state.get("authenticated"):
    st.title("🔴 X-MED | Laudos IA")
    entered = st.text_input("Senha de acesso", type="password")
    if st.button("Entrar"):
        if hmac.compare_digest(entered, password):
            st.session_state.authenticated = True
            st.rerun()
        else:
            time.sleep(1)
            st.error("Senha incorreta.")
    st.stop()

st.markdown("## 🔴 X-MED | Laudos IA")
st.warning("Versão experimental. Não utilizar para diagnóstico ou assistência.")

if st.button("Sair"):
    st.session_state.clear()
    st.rerun()

if not st.checkbox("Confirmo que os exames são sintéticos ou anonimizados, inclusive nos pixels, e autorizados para pesquisa"):
    st.stop()

files = st.file_uploader(
    "Importar imagens DICOM ou ZIP",
    accept_multiple_files=True
)

images = []

if len(files) > 20 or sum(f.size for f in files) > 100_000_000:
    st.error("Limite de 20 arquivos e 100 MB.")
    st.stop()

for f in files:
    try:
        raw = f.getvalue()
        if zipfile.is_zipfile(io.BytesIO(raw)):
            with zipfile.ZipFile(io.BytesIO(raw)) as z:
                entries = [i for i in z.infolist() if not i.is_dir()]
                if len(entries) > 100 or sum(i.file_size for i in entries) > 200_000_000:
                    raise ValueError("ZIP excede limite")
                blobs = [z.read(i) for i in entries]
        else:
            blobs = [raw]

        for b in blobs:
            try:
                ds = pydicom.dcmread(io.BytesIO(b))

                if ds.get("Modality") not in ("CR", "DX"):
                    raise ValueError("Somente raio-X")

                if int(ds.get("NumberOfFrames", 1)) != 1 or int(ds.get("SamplesPerPixel", 1)) != 1:
                    raise ValueError("Formato não suportado")

                if ds.get("BurnedInAnnotation") == "YES":
                    raise ValueError("Possível identificação")

                if int(ds.Rows) * int(ds.Columns) > 16_000_000:
                    raise ValueError("Imagem muito grande")

                a = np.asarray(
                    apply_voi_lut(
                        apply_modality_lut(ds.pixel_array, ds), ds
                    ), dtype=float
                )

                if a.ndim != 2:
                    raise ValueError("Formato inválido")

                lo, hi = np.percentile(a, [0.5, 99.5])
                a = np.clip((a-lo)/max(hi-lo, 1e-9), 0, 1)

                if ds.PhotometricInterpretation == "MONOCHROME1":
                    a = 1-a

                if len(images) >= 20:
                    raise ValueError("Limite de imagens")

                images.append(a)

            except Exception:
                st.error("Imagem inválida, restrita ou não suportada.")

    except Exception:
        st.error("Falha na importação.")

left, right = st.columns(2)

with left:
    st.subheader("Visualizador DICOM")

    if images:
        idx = st.selectbox(
            "Imagem",
            range(len(images)),
            format_func=lambda x: f"Imagem {x+1}"
        )

        contrast = st.slider("Contraste", 0.5, 3.0, 1.0)
        brightness = st.slider("Brilho", -0.5, 0.5, 0.0)

        a = np.clip(
            (images[idx]-0.5)*contrast+0.5+brightness,
            0, 1
        )

        st.image(
            Image.fromarray((a*255).astype("uint8")),
            use_container_width=True
        )
    else:
        st.info("Importe um exame de raio-X.")

with right:
    st.subheader("Pré-laudo editável")

    st.caption("Integração GPT ainda não configurada.")

    draft = st.text_area(
        "Texto experimental",
        "TÉCNICA:\n\nACHADOS:\n\nCONCLUSÃO:\n",
        height=300
    )

    st.code(draft, language=None)
    st.caption("Utilize o botão de copiar acima.")
