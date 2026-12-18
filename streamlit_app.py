import io
import base64
import hashlib
import zipfile
import os
import hmac
import time
import streamlit as st
import pydicom
import numpy as np
from PIL import Image
from openai import OpenAI, APIError
from pydicom.pixels import apply_modality_lut, apply_voi_lut, apply_presentation_lut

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

st.markdown("## 🔴 X-MED | Laudos IA 2.0")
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
studies = []
views = []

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

                raw_pixels = ds.pixel_array
                valid = np.isfinite(raw_pixels)

                if "PixelPaddingValue" in ds:
                    pad = int(ds.PixelPaddingValue)
                    limit = int(ds.get("PixelPaddingRangeLimit", pad))
                    valid &= ~((raw_pixels >= min(pad, limit)) & (raw_pixels <= max(pad, limit)))

                if not valid.any():
                    raise ValueError("Sem pixels válidos")

                modality = apply_modality_lut(raw_pixels, ds)

                has_voi = "VOILUTSequence" in ds or (
                    "WindowCenter" in ds and "WindowWidth" in ds
                )

                a = np.asarray(apply_voi_lut(modality, ds), dtype=float)

                if a.ndim != 2:
                    raise ValueError("Formato inválido")

                has_presentation = (
                    "PresentationLUTSequence" in ds
                    or "PresentationLUTShape" in ds
                )

                if has_presentation:
                    a = np.asarray(apply_presentation_lut(a, ds), dtype=float)

                if has_voi:
                    lo, hi = np.min(a[valid]), np.max(a[valid])
                else:
                    lo, hi = np.percentile(a[valid], [0.5, 99.5])

                if hi <= lo:
                    raise ValueError("Imagem sem contraste")

                a = np.clip((a-lo)/(hi-lo), 0, 1)

                if not has_presentation and ds.PhotometricInterpretation == "MONOCHROME1":
                    a = 1-a

                a[~valid] = 0

                if len(images) >= 20:
                    raise ValueError("Limite de imagens")

                images.append(a)
                studies.append(str(ds.get("StudyInstanceUID", "")))
                views.append(str(ds.get("ViewPosition", "Não informada")))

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

        st.caption(
            f"Resolução original: {images[idx].shape[1]} × {images[idx].shape[0]} pixels"
        )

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

    selected = st.multiselect(
        "Incidências para análise",
        list(range(len(images))),
        default=list(range(len(images))) if len(images) <= 2 else [],
        format_func=lambda i: f"Imagem {i+1} — {views[i]}"
    )

    same_study = (
        bool(selected)
        and bool(studies[selected[0]])
        and len({studies[i] for i in selected}) == 1
    )

    if selected and not same_study:
        st.warning("Selecione apenas imagens de um mesmo estudo DICOM identificado.")

    consent = st.checkbox(
        "Confirmo que as imagens selecionadas são anonimizadas e autorizadas para envio à API externa, exclusivamente para teste."
    )

    if st.button(
        "Gerar pré-laudo experimental",
        disabled=not (key and same_study and consent and len(selected) <= 4)
    ):
        prompt = """
        Produza um rascunho experimental em português
        para avaliação por radiologista.

        Estruture em:
        TÉCNICA
        ACHADOS
        CONCLUSÃO

        Considere conjuntamente as imagens fornecidas.

        Diferencie limitações técnicas observáveis
        de limitações da sua própria capacidade
        de interpretação.

        Não atribua baixa qualidade à aquisição
        apenas por não conseguir avaliar detalhes.

        Organize a revisão experimental por:
        - Qualidade técnica e posicionamento.
        - Campos pulmonares.
        - Pleuras.
        - Silhueta cardíaca.
        - Mediastino.
        - Hilos pulmonares.
        - Diafragma e seios costofrênicos.
        - Estruturas ósseas visíveis.
        - Espaços retrocardíaco e retroesternal,
          quando houver incidência em perfil.

        Não invente incidências, histórico ou achados.
        Declare limitações de qualidade, resolução
        e incerteza.

        Não afirme normalidade quando uma estrutura
        não puder ser avaliada.

        Não forneça conduta clínica.
        Este resultado não é um laudo validado.
        """

        content = [
            {"type": "input_text", "text": prompt}
        ]

        total_bytes = 0

        for i in selected:
            img = Image.fromarray(
                (images[i]*255).astype("uint8")
            )

            buf = io.BytesIO()
            img.save(buf, format="PNG", compress_level=6)

            total_bytes += len(buf.getvalue())

            content.append({
                "type": "input_text",
                "text": f"Imagem {i+1}; incidência informada no DICOM: {views[i]}"
            })

            content.append({
                "type": "input_image",
                "image_url": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii"),
                "detail": "high"
            })

        if total_bytes > 30_000_000:
            st.error("Imagens excedem o limite experimental de envio.")
            st.stop()

        try:
            with st.spinner("Gerando rascunho experimental..."):
                client = OpenAI(
                    api_key=key,
                    timeout=90,
                    max_retries=1
                )

                result = client.responses.create(
                    model=os.environ.get("OPENAI_MODEL", "gpt-4.1"),
                    input=[
                        {"role": "user", "content": content}
                    ],
                    max_output_tokens=1800,
                    store=False
                )

                if not result.output_text.strip():
                    st.error("A API não retornou texto. Tente novamente.")
                else:
                    st.session_state["draft"] = result.output_text

        except APIError as exc:
            status = getattr(exc, "status_code", None)
            st.error(
                f"Falha na API (HTTP {status or 'indisponível'}). Confira créditos, permissões e configuração do modelo."
            )

        except Exception:
            st.error("Não foi possível gerar o rascunho. Verifique a configuração do servidor.")

    draft = st.text_area(
        "Texto experimental — revisão médica obrigatória",
        key="draft",
        height=300
    )

    st.code(draft, language=None)

    st.caption(
        "Utilize o botão de copiar acima. Não utilizar para assistência clínica."
    )
