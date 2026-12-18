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

if st.radio('Modalidade de trabalho', ['Raio-X / Tomografia', 'Densitometria óssea (DXA)']) == 'Densitometria óssea (DXA)':
    from PIL import ImageOps
    import json
    st.subheader('Densitometria óssea — pré-laudo experimental')
    st.info('Use fotos anonimizadas da folha de resultados. A foto não permite medir densidade óssea nem validar a aquisição.')
    mode = st.radio('Como adicionar fotos?', ['Câmera', 'Galeria'], horizontal=True, key='dxa_mode')
    if 'dxa_camera_saved' not in st.session_state:
        st.session_state['dxa_camera_saved'] = []
    if mode == 'Câmera':
        shot = st.camera_input('Tirar foto do resultado anonimizado', key='dxa_camera')
        if st.button('Adicionar foto', disabled=shot is None, key='dxa_add'):
            saved = st.session_state['dxa_camera_saved']
            if len(saved) < 6 and all(f.getvalue() != shot.getvalue() for f in saved):
                saved.append(shot)
            elif len(saved) >= 6:
                st.warning('Limite de 6 fotos.')
        if st.button('Limpar fotos da câmera', key='dxa_clear'):
            st.session_state['dxa_camera_saved'] = []
        photos = st.session_state['dxa_camera_saved']
    else:
        photos = st.file_uploader('Selecionar fotos da galeria', type=['jpg','jpeg','png'], accept_multiple_files=True, key='dxa_photos_v2') or []
    if photos:
        st.success(f'{len(photos)} foto(s) carregada(s). Confira as imagens abaixo.')
    else:
        st.info('Nenhuma foto carregada. Na câmera, tire a foto e clique em Adicionar foto.')
    fp = hashlib.sha256(b''.join(hashlib.sha256(f.getvalue()).digest() for f in photos)).hexdigest()
    if st.session_state.get('dxa_fp') != fp:
        st.session_state['dxa_fp'] = fp
        for k in ['dxa_rows','dxa_text','dxa_confirm','dxa_second']:
            st.session_state.pop(k, None)
    content = [{'type':'input_text','text':'Leia somente as tabelas impressas de DXA. Extraia apenas coluna lombar combinada L1-L4 (ou combinação explicitamente selecionada), colo femoral e fêmur total, com lateralidade explícita. Ignore Ward, trocanter, diáfise e vértebras isoladas. Não invente nem calcule valores. Retorne JSON array com local, dmo, t_score, z_score, todos strings; vazio se ilegível. Confira cada coluna e sinal. Não transcreva identificadores.'}]
    valid = bool(photos) and len(photos)<=6 and sum(f.size for f in photos)<=30_000_000
    if valid:
        try:
            for f in photos:
                im = Image.open(io.BytesIO(f.getvalue()))
                if im.width*im.height > 24_000_000: raise ValueError('Imagem grande')
                im = ImageOps.exif_transpose(im).convert('RGB')
                st.image(im, caption='Confira legibilidade e ausência de identificação', width=350)
                im.thumbnail((3200,3200))
                buf=io.BytesIO(); im.save(buf, format='JPEG', quality=97)
                content.append({'type':'input_image','image_url':'data:image/jpeg;base64,'+base64.b64encode(buf.getvalue()).decode('ascii'),'detail':'high'})
        except Exception:
            valid=False; st.error('Foto inválida ou muito grande.')
    elif photos:
        st.error('Limite: 6 fotos e 30 MB.')
    consent=st.checkbox('Fotos sem identificação, autorizadas para envio externo exclusivamente para pesquisa', key='dxa_consent')
    if st.button('Analisar densitometria', disabled=not(valid and consent)):
        try:
            key=os.environ.get('OPENAI_API_KEY') or st.secrets.get('OPENAI_API_KEY','')
            if not key:
                raise ValueError('API não configurada')
            with st.spinner('Lendo os resultados das fotos...'):
                result=OpenAI(api_key=key,timeout=90,max_retries=1).responses.create(model=os.environ.get('OPENAI_MODEL','gpt-4.1'),input=[{'role':'user','content':content}],max_output_tokens=3500,store=False)
                raw=result.output_text.strip()
                if raw.startswith('```'): raw=raw.split('\n',1)[1].rsplit('```',1)[0]
                rows=json.loads(raw)
                if not isinstance(rows,list) or not rows or len(rows)>30: raise ValueError('Formato')
                clean=[{k:str(r.get(k) if r.get(k) is not None else '')[:120] for k in ['local','dmo','t_score','z_score']} for r in rows if isinstance(r,dict) and r.get('local')]
                if not clean: raise ValueError('Sem resultados')
                second=OpenAI(api_key=key,timeout=90,max_retries=1).responses.create(model=os.environ.get('OPENAI_MODEL','gpt-4.1'),input=[{'role':'user','content':content}],max_output_tokens=3500,store=False)
                raw2=second.output_text.strip()
                if raw2.startswith('```'): raw2=raw2.split('\n',1)[1].rsplit('```',1)[0]
                rows2=json.loads(raw2)
                st.session_state['dxa_second']=rows2
                st.session_state['dxa_rows']=clean
                st.session_state.pop('dxa_confirm',None)
                st.session_state.pop('dxa_text',None)
        except APIError as exc:
            status=getattr(exc,'status_code',None)
            st.error(f'Falha na API: {type(exc).__name__} (HTTP {status or "indisponível"}). Confira a configuração, o modelo e os créditos.')
        except (ValueError, IndexError):
            st.error('API sem configuração ou resposta sem valores válidos. Confira a configuração e a legibilidade das fotos.')
        except Exception as exc:
            st.error(f'Falha na análise: {type(exc).__name__}. Confira a configuração do servidor.')
    if not st.session_state.get('dxa_rows'):
        if st.button('Digitar valores manualmente', key='dxa_manual'):
            st.session_state['dxa_rows']=[{'local':r,'dmo':'','t_score':'','z_score':''} for r in ['Coluna lombar L1-L4','Colo femoral','Fêmur total']]
        else:
            st.info('Carregue as fotos, marque a autorização e clique em Analisar densitometria. Os valores aparecerão aqui.')
            st.stop()
    st.info('Confira todos os valores com o exame original. As duas leituras podem errar, mesmo quando concordam.')
    if 'dxa_second' in st.session_state:
        with st.expander('Segunda leitura independente — compare os valores', expanded=False):
            st.write(st.session_state['dxa_second'])
    group=st.selectbox('Grupo clínico confirmado pelo médico',['Não informado','Mulher pós-menopausa','Homem com 50 anos ou mais','Mulher pré-menopausa adulta','Homem adulto abaixo de 50 anos','Outro / pediátrico'])
    st.caption('Confira os números e marque Válida apenas nas regiões tecnicamente adequadas. Não marque Ward, trocanter ou vértebras isoladas.')
    rows=st.data_editor([dict(r, valida=False) for r in st.session_state['dxa_rows']],num_rows='dynamic',key='dxa_review_'+fp,use_container_width=True,column_config={'valida':st.column_config.CheckboxColumn('Válida',default=False),'local':'Região','dmo':'DMO (g/cm²)','t_score':'T-score','z_score':'Z-score'})
    selected=[r for r in rows if r.get('local') and r.get('valida') is True]
    with st.expander('Informações adicionais (opcional)', expanded=False):
        equipment=st.text_input('Equipamento')
        indication=st.text_input('Indicação clínica')
        quality=st.text_area('Qualidade técnica e artefatos')
        comparison=st.text_area('Comparação com exames anteriores')
    import re
    def number(v):
        v=str(v).strip().replace('−','-').replace(',','.')
        if not re.fullmatch(r'[+-]?\d+(?:\.\d+)?',v): raise ValueError('Score inválido')
        return float(v)
    def eligible(r):
        name=str(r['local']).lower().replace('–','-')
        return bool(re.search(r'l[1-4]\s*-\s*l[1-4]',name) or ('colo' in name and ('direit' in name or 'esquerd' in name)) or ('total' in name and ('fêmur' in name or 'femur' in name or 'quadril' in name) and ('direit' in name or 'esquerd' in name))) and not any(x in name for x in ['ward','trocanter','diáfise'])
    classification='Classificação pendente de avaliação médica.'
    try:
        if not selected or not all(eligible(r) for r in selected): raise ValueError('Regiões inválidas')
        if group in ['Mulher pós-menopausa','Homem com 50 anos ou mais']:
            score=min(number(r['t_score']) for r in selected)
            classification=('Osteoporose densitométrica.' if score<=-2.5 else 'Baixa massa óssea (osteopenia).' if score<-1 else 'Densidade mineral óssea dentro dos limites da normalidade.')
            classification+=f' Menor T-score válido: {score:+.1f}.'
        elif group in ['Mulher pré-menopausa adulta','Homem adulto abaixo de 50 anos']:
            score=min(number(r['z_score']) for r in selected)
            classification=('DMO abaixo do esperado para a idade.' if score<=-2 else 'DMO dentro do esperado para a idade.')
    except (ValueError,TypeError,KeyError):
        pass
    signature=hashlib.sha256(json.dumps([rows,selected,group,quality,equipment,indication,comparison],ensure_ascii=False,default=str).encode()).hexdigest()
    confirmed=st.checkbox('Conferi os valores e a validade técnica das regiões com o exame original',key='dxa_confirm_'+signature)
    if classification.startswith('Classificação pendente'):
        st.caption('Classificação indisponível: confira grupo clínico, regiões e escores.')
    if st.button('Gerar pré-laudo',disabled=not(confirmed and selected and group!='Não informado')):
        lines=['DENSITOMETRIA ÓSSEA — PRÉ-LAUDO EXPERIMENTAL','','TÉCNICA','Absorciometria por dupla energia de raios X (DXA).']
        for label,value in [('Equipamento',equipment),('Indicação',indication),('Qualidade técnica',quality)]:
            if value.strip(): lines.append(label+': '+value.strip())
        lines+=['','RESULTADOS']
        for r in selected:
            lines.append(f"{r['local']}: DMO {r.get('dmo') or 'não informado'}; T-score {r.get('t_score') or 'não informado'}; Z-score {r.get('z_score') or 'não informado'}.")
        lines+=['','CONCLUSÃO',classification,*(['Comparação: '+comparison.strip()] if comparison.strip() else []),'','Rascunho experimental sujeito à revisão médica; não é laudo assinado.']
        st.session_state['dxa_text_'+signature]='\n'.join(lines)
    if st.session_state.get('dxa_text_'+signature):
        draft=st.text_area('Pré-laudo editável — não validado',key='dxa_text_'+signature,height=350)
        st.code(draft,language=None)
    st.caption('Referências: CBR/PADI e ISCD Official Adult Positions. Uso experimental; não utilizar para assistência clínica.')
    st.stop()

source = st.radio("Origem", ["Importação manual", "Recepção DICOM local", "Exames recebidos"])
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
elif source == "Exames recebidos":
    import urllib.request
    import json
    import re
    from urllib.parse import quote
    files = []
    class ReceivedFile(io.BytesIO):
        @property
        def size(self): return len(self.getbuffer())
    endpoint = os.environ.get("DICOM_STORAGE_URL", "").rstrip("/")
    token = os.environ.get("DICOM_STORAGE_TOKEN", "")
    api_key = os.environ.get("DICOM_STORAGE_API_KEY", "")
    def storage_request(path, payload=None):
        if not endpoint.startswith("https://") or not token or not api_key:
            raise ValueError("Configuração ausente")
        req = urllib.request.Request(endpoint + path, data=payload, headers={
            "Authorization": "Bearer " + token, "apikey": api_key,
            "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as res:
            data = res.read(200_000_001)
            if len(data) > 200_000_000: raise ValueError("Limite de tamanho")
            return data
    st.button("Atualizar lista de exames")
    try:
        entries = json.loads(storage_request("/storage/v1/object/list/dicom-testes", json.dumps({"prefix":"", "limit":100,"offset":0,"sortBy":{"column":"created_at","order":"desc"}}).encode()))
        names = [e["name"] for e in entries if re.fullmatch(r"[a-f0-9]{32}\.zip", e.get("name", ""))]
        chosen = st.selectbox("Exame recebido (código de teste)", names, index=None)
        if chosen and st.checkbox("Confirmo que este estudo foi revisado e anonimizado"):
            files = [ReceivedFile(storage_request("/storage/v1/object/authenticated/dicom-testes/" + quote(chosen, safe="")))]
    except Exception:
        st.info("Caixa de entrada indisponível. Configure o armazenamento privado e as credenciais no servidor.")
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
            window = st.selectbox("Janela TC", ["Cérebro", "Subdural", "Pulmão", "Osso", "Partes moles"])
            center, width = {"Cérebro": (40,80), "Subdural": (75,200), "Pulmão": (-600,1500), "Osso": (400,1800), "Partes moles": (40,400)}[window]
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
        st.warning("TC: revisão manual experimental; análise automática não validada e desativada.")
        region = st.selectbox("Região da TC", ["Crânio", "Tórax", "Abdome total e pelve"])
        phase = st.selectbox("Contraste / fase (confirmação manual)", ["Não informado", "Sem contraste", "Arterial", "Venosa / portal", "Tardia", "Multifásico"])
        anatomy = {
            "Crânio": ["Parênquima cerebral", "Ventrículos e cisternas", "Linha média", "Espaços extra-axiais", "Calota e base craniana"],
            "Tórax": ["Pulmões e vias aéreas", "Pleuras", "Mediastino e hilos", "Coração e grandes vasos", "Parede torácica e ossos"],
            "Abdome total e pelve": ["Fígado e vias biliares", "Baço e pâncreas", "Adrenais, rins e vias urinárias", "Alças intestinais e apêndice", "Vasos e linfonodos", "Peritônio e retroperitônio", "Órgãos pélvicos e ossos"]
        }[region]
        ct_indices = [i for i, a in enumerate(ct_data) if a is not None]
        groups = {}
        for i in ct_indices:
            groups.setdefault((studies[i], series_ids[i]), []).append(i)
        st.write("Séries recebidas (não comprova cobertura completa):")
        for n, indices in enumerate(groups.values(), 1):
            gaps = np.abs(np.diff([positions[i] for i in indices]))
            positive = gaps[gaps > 0.001]
            irregular = bool(len(positive) and np.any(positive > 1.5*np.median(positive)))
            st.caption(f"Série {n}: {len(indices)} cortes; " + ("espaçamento irregular — conferir" if irregular else "conferir cobertura e geometria no original"))
        if st.button("Preparar roteiro de revisão TC"):
            st.session_state["draft"] = f"TC DE {region.upper()} — ROTEIRO EXPERIMENTAL\nTÉCNICA: contraste/fase informada: {phase}. Confirmar séries e cobertura.\n\nACHADOS (preencher após revisão médica):\n" + "\n".join(f"{a}: não avaliado." for a in anatomy) + "\n\nCONCLUSÃO: pendente de avaliação médica."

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
