import streamlit as st

# Set the title and favicon that appear in the Browser's tab bar
import io
import base64
import hashlib
from openai import OpenAI, APIError
import zipfile
import os
import hmac
import time
import streamlit as st
import pydicom
import numpy as np
from PIL import Image
from pydicom.pixels import apply_modality_lut, apply_voi_lut, apply_presentation_lut

st.set_page_config(
    page_title="Laudos Online 2.0",
    page_icon="🩻",
    layout="wide"
)

password = os.environ.get("XMED_ACCESS_PASSWORD", "")

if not password:
    st.error("Configure a senha de acesso no servidor.")
    st.stop()

if not st.session_state.get("authenticated"):
    st.title("Laudos Online 2.0")
    entered = st.text_input("Senha de acesso", type="password")
    if st.button("Entrar"):
        if hmac.compare_digest(entered, password):
            st.session_state.authenticated = True
            st.rerun()
        else:
            time.sleep(1)
            st.error("Senha incorreta.")
    st.stop()

st.markdown("## Laudos Online 2.0")
st.warning("Versão experimental. Não utilizar para diagnóstico ou assistência.")

if st.button("Sair"):
    st.session_state.clear()
    st.rerun()

if not st.checkbox("Confirmo que os exames são sintéticos ou anonimizados, inclusive nos pixels, e autorizados para pesquisa"):
    st.stop()

source = st.radio("Origem", ["Importação manual", "Recepção DICOM local"])
if source == "Recepção DICOM local":
    st.info("Envie exames de teste anonimizados ao Orthanc pelo Weasis. O receptor deve estar no mesmo computador que executa esta versão local.")
    st.code("AE Title: ORTHANC | Porta: 4242 | IP: 127.0.0.1 (mesmo PC)")
    import urllib.request
    import json
    class LocalFile(io.BytesIO):
        @property
        def size(self): return len(self.getbuffer())
    def orthanc_get(path):
        request = urllib.request.Request("http://127.0.0.1:8042" + path)
        user = os.environ.get("ORTHANC_USER", "")
        secret = os.environ.get("ORTHANC_PASSWORD", "")
        if user and secret:
            request.add_header("Authorization", "Basic " + base64.b64encode(f"{user}:{secret}".encode()).decode())
        with urllib.request.urlopen(request, timeout=15) as response:
            data = response.read(200_000_001)
            if len(data) > 200_000_000: raise ValueError("Limite de tamanho")
            return data
    files = []
    if os.environ.get("LOCAL_DICOM_ENABLED") == "1":
        try:
            ids = json.loads(orthanc_get("/studies"))
            study = st.selectbox("Estudo recebido (ID interno)", ids, index=None)
            if study and st.checkbox("Estudo já anonimizado e autorizado para pesquisa"):
                files = [LocalFile(orthanc_get("/studies/" + study + "/archive"))]
        except Exception:
            st.warning("Receptor local indisponível ou estudo excede o limite.")
    else:
        st.info("Recepção local desativada neste servidor. Use a instalação local; não exponha o Orthanc à internet.")
else:
    files = st.file_uploader(
    "Importar imagens DICOM ou ZIP",
    accept_multiple_files=True
)

images = []
ct_data = []
series_ids = []
positions = []
studies = []
views = []

if len(files) > 20 or sum(f.size for f in files) > 200_000_000:
    st.error("Limite de 20 arquivos e 200 MB.")
    st.stop()

for f in files:
    try:
        raw = f.getvalue()
        if zipfile.is_zipfile(io.BytesIO(raw)):
            with zipfile.ZipFile(io.BytesIO(raw)) as z:
                entries = [i for i in z.infolist() if not i.is_dir()]
                if len(entries) > 600 or sum(i.file_size for i in entries) > 200_000_000:
                    raise ValueError("ZIP excede limite")
                blobs = [z.read(i) for i in entries]
        else:
            blobs = [raw]

        for b in blobs:
            try:
                ds = pydicom.dcmread(io.BytesIO(b))

                if ds.get("Modality") not in ("CR", "DX", "CT"):
                    raise ValueError("Modalidade não suportada")

                if int(ds.get("NumberOfFrames", 1)) != 1 or int(ds.get("SamplesPerPixel", 1)) != 1:
                    raise ValueError("Formato não suportado")

                if ds.get("BurnedInAnnotation") == "YES":
                    raise ValueError("Possível identificação")

                if int(ds.Rows) * int(ds.Columns) > 16_000_000:
                    raise ValueError("Imagem muito grande")

                raw_pixels = ds.pixel_array
                valid = np.isfinite(raw_pixels)
                if "PixelPaddingValue" in ds:
                    pad = int(ds.PixelPaddingValue)
                    limit = int(ds.get("PixelPaddingRangeLimit", pad))
                    valid &= ~((raw_pixels >= min(pad, limit)) & (raw_pixels <= max(pad, limit)))
                if not valid.any():
                    raise ValueError("Sem pixels válidos")
                modality = apply_modality_lut(raw_pixels, ds)
                is_ct = ds.Modality == "CT"
                has_voi = "VOILUTSequence" in ds or ("WindowCenter" in ds and "WindowWidth" in ds)
                a = np.asarray(apply_voi_lut(modality, ds), dtype=float)
                if a.ndim != 2:
                    raise ValueError("Formato inválido")
                has_presentation = "PresentationLUTSequence" in ds or "PresentationLUTShape" in ds
                if has_presentation:
                    a = np.asarray(apply_presentation_lut(a, ds), dtype=float)
                lo, hi = (np.min(a[valid]), np.max(a[valid])) if has_voi else np.percentile(a[valid], [0.5, 99.5])
                if hi <= lo:
                    raise ValueError("Imagem sem contraste")
                a = np.clip((a-lo)/(hi-lo), 0, 1)
                if not has_presentation and ds.PhotometricInterpretation == "MONOCHROME1":
                    a = 1-a
                a[~valid] = 0

                if len(images) >= 600:
                    raise ValueError("Limite de imagens")

                if is_ct:
                    a = np.clip((np.asarray(modality, dtype=np.float32) - 0) / 80, 0, 1)
                images.append(a.astype(np.float32))
                ct_data.append(np.asarray(modality, dtype=np.float32) if is_ct else None)
                series_ids.append(str(ds.get("SeriesInstanceUID", "")))
                try:
                    orient = np.asarray(ds.ImageOrientationPatient, dtype=float)
                    pos = float(np.dot(np.asarray(ds.ImagePositionPatient, dtype=float), np.cross(orient[:3], orient[3:])))
                except Exception:
                    pos = float(ds.get("InstanceNumber", len(images)))
                positions.append(pos)
                studies.append(str(ds.get("StudyInstanceUID", "")))
                views.append(str(ds.get("ViewPosition", "Não informada")))

            except Exception:
                st.error("Imagem inválida, restrita ou não suportada.")

    except Exception:
        st.error("Falha na importação.")

order = sorted(range(len(images)), key=lambda i: (studies[i], series_ids[i], positions[i]))
images, ct_data, studies, views, series_ids, positions = ([seq[i] for i in order] for seq in (images, ct_data, studies, views, series_ids, positions))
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

        st.caption(f"Resolução original: {images[idx].shape[1]} × {images[idx].shape[0]} pixels")
        base = images[idx]
        if ct_data[idx] is not None:
            window = st.selectbox("Janela TC", ["Cérebro", "Pulmão", "Osso", "Partes moles"])
            center, width = {"Cérebro": (40,80), "Pulmão": (-600,1500), "Osso": (400,1800), "Partes moles": (40,400)}[window]
            base = np.clip((ct_data[idx] - (center-width/2))/width, 0, 1)
        a = np.clip(
            (base-0.5)*contrast+0.5+brightness,
            0, 1
        )

        st.image(
            Image.fromarray((a*255).astype("uint8")),
            use_container_width=True
        )
    else:
        st.info("Importe um exame de raio-X ou TC.")

with right:
    st.subheader("Pré-laudo editável")
    key = os.environ.get("OPENAI_API_KEY", "")
    if not key:
        key = st.secrets.get("OPENAI_API_KEY", "")
    fingerprint = hashlib.sha256()
    for f in files:
        fingerprint.update(hashlib.sha256(f.getvalue()).digest())
    if st.session_state.get("exam_fingerprint") != fingerprint.hexdigest():
        st.session_state["exam_fingerprint"] = fingerprint.hexdigest()
        st.session_state["draft"] = "TÉCNICA:\n\nACHADOS:\n\nCONCLUSÃO:\n"
    if not key:
        st.warning("OPENAI_API_KEY não configurada no servidor.")
    if any(x is not None for x in ct_data):
        st.warning("TC: visualização experimental. Avaliação automática desativada até validação de séries completas; cortes isolados não excluem alterações.")
    selected = st.multiselect("Incidências para análise", list(range(len(images))), default=list(range(len(images))) if len(images) <= 2 else [], format_func=lambda i: f"Imagem {i+1} — {views[i]}")
    same_study = bool(selected) and bool(studies[selected[0]]) and len({studies[i] for i in selected}) == 1
    if selected and not same_study:
        st.warning("Selecione apenas imagens de um mesmo estudo DICOM identificado.")
    consent = st.checkbox("Confirmo que as imagens selecionadas são anonimizadas e autorizadas para envio à API externa, exclusivamente para teste.")
    if st.button("Gerar pré-laudo experimental", disabled=not (key and same_study and consent and len(selected) <= 4 and all(ct_data[i] is None for i in selected))):
        content = [{"type": "input_text", "text": "Produza um rascunho experimental em português para avaliação por radiologista, com TÉCNICA, ACHADOS e CONCLUSÃO. Considere conjuntamente as imagens fornecidas. Diferencie limitações técnicas observáveis de limitações da sua própria capacidade de interpretação. Não atribua baixa qualidade à aquisição apenas por não conseguir avaliar detalhes. Organize a revisão experimental por pulmões, pleuras, silhueta cardíaca, mediastino, hilos, diafragma e estruturas ósseas visíveis; considere espaços retrocardíaco e retroesternal quando houver perfil. Não invente incidências, histórico ou achados. Declare limitações de qualidade, resolução e incerteza; não afirme normalidade se não for possível avaliar. Não forneça conduta clínica. Este resultado não é um laudo validado."}]
        total_bytes = 0
        for i in selected:
            img = Image.fromarray((images[i]*255).astype("uint8"))
            # Preserve native dimensions; API may still rescale internally.
            buf = io.BytesIO()
            img.save(buf, format="PNG", compress_level=6)
            total_bytes += len(buf.getvalue())
            content.append({"type": "input_text", "text": f"Imagem {i+1}; incidência informada no DICOM: {views[i]}"})
            content.append({"type": "input_image", "image_url": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii"), "detail": "high"})
        if total_bytes > 30_000_000:
            st.error("Imagens excedem o limite experimental de envio. Selecione menos incidências.")
            st.stop()
        try:
            with st.spinner("Gerando rascunho experimental..."):
                client = OpenAI(api_key=key, timeout=90, max_retries=1)
                result = client.responses.create(model=os.environ.get("OPENAI_MODEL", "gpt-4.1"), input=[{"role": "user", "content": content}], max_output_tokens=1800, store=False)
                if not result.output_text.strip():
                    st.error("A API não retornou texto. Tente novamente.")
                else:
                    st.session_state["draft"] = result.output_text
        except APIError as exc:
            status = getattr(exc, "status_code", None)
            st.error(f"Falha na API (HTTP {status or 'indisponível'}). Confira créditos, permissões e configuração do modelo.")
        except Exception:
            st.error("Não foi possível gerar o rascunho. Verifique a configuração do servidor.")
    draft = st.text_area("Texto experimental — revisão médica obrigatória", key="draft", height=300)
    st.code(draft, language=None)
    st.caption("Utilize o botão de copiar acima. Não utilizar para assistência clínica.")
