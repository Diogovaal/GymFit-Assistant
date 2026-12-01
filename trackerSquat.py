import os
import platform
import time
import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

if platform.system() == "Windows":
    import winsound

caminho_modelo = "pose_landmarker_lite.task"

# --- MODO ARQUIVO MP4 (deixe ativo para vídeo e comente estas 3 linhas para usar webcam) ---
usar_webcam = False
caminho_video = os.path.join("videosTestes", "testeComErroreAcerto.mp4 ")
cap = cv2.VideoCapture(caminho_video)

# --- MODO WEBCAM (descomente estas 4 linhas para usar webcam) ---
#usar_webcam = True
#cap = cv2.VideoCapture(0)
#cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
#cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

if not os.path.exists(caminho_modelo):
    print(f"Erro: Modelo '{caminho_modelo}' não encontrado na pasta do projeto.")
    exit()

if not cap.isOpened():
    print("Erro: Não foi possível abrir o vídeo ou a webcam.")
    exit()

fps = cap.get(cv2.CAP_PROP_FPS)
if not fps or fps <= 0:
    fps = 30.0

base_options = mp_python.BaseOptions(model_asset_path=caminho_modelo)
options = vision.PoseLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_poses=1,
    min_pose_detection_confidence=0.5,
    min_pose_presence_confidence=0.5,
    min_tracking_confidence=0.5,
)

landmarker = vision.PoseLandmarker.create_from_options(options)


def calcular_angulo_3_pontos(p_a, p_b, p_c):
    """Calcula o ângulo interno (em graus) no vértice 'p_b' usando NumPy."""
    a = np.array(p_a, dtype=np.float64)
    b = np.array(p_b, dtype=np.float64)
    c = np.array(p_c, dtype=np.float64)

    ba = a - b
    bc = c - b

    norma_ba = np.linalg.norm(ba)
    norma_bc = np.linalg.norm(bc)
    if norma_ba == 0 or norma_bc == 0:
        return 180.0

    cos_ang = np.clip(np.dot(ba, bc) / (norma_ba * norma_bc), -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_ang)))


def ponto_para_pixel(lm, largura, altura):
    """Converte landmark normalizado (0..1) para (x, y) em pixels e visibilidade."""
    vis = float(lm.visibility) if lm.visibility is not None else 0.0
    return (int(lm.x * largura), int(lm.y * altura)), vis


estado = "EM_PE"
repeticoes = 0
menor_angulo_joelho = 180.0
iniciou_descida = False
desceu_suficiente = False
erro_amplitude_ciclo = False

pausado = False
ultimo_frame = None
ultimo_som_rep = 0.0
ultimo_som_erro = 0.0
frame_idx = 0
ultimo_timestamp_ms = -1
tempo_inicio = time.time()


def tocar_som_evento(tipo="rep"):
    """Toca som sem travar o vídeo, respeitando cooldown por tipo de evento."""
    global ultimo_som_rep, ultimo_som_erro
    agora = time.time()

    if tipo == "rep":
        if agora - ultimo_som_rep < 1.2:
            return
        ultimo_som_rep = agora
        alias = "SystemAsterisk"
    else:
        if agora - ultimo_som_erro < 2.5:
            return
        ultimo_som_erro = agora
        alias = "SystemHand"

    if platform.system() == "Windows":
        winsound.PlaySound(alias, winsound.SND_ALIAS | winsound.SND_ASYNC)
    else:
        print("\a", end="", flush=True)


print("Controles: [p] Pausar/Continuar | [r] Zerar contagem | [q] Sair")

while True:
    if not pausado or ultimo_frame is None:
        ret, frame = cap.read()
        if not ret:
            print("Fim do vídeo.")
            break
        ultimo_frame = frame.copy()
        if usar_webcam:
            timestamp_ms = int((time.time() - tempo_inicio) * 1000)
        else:
            timestamp_ms = int((frame_idx / fps) * 1000)
        if timestamp_ms <= ultimo_timestamp_ms:
            timestamp_ms = ultimo_timestamp_ms + 1
        ultimo_timestamp_ms = timestamp_ms
        frame_idx += 1
    else:
        frame = ultimo_frame.copy()

    altura, largura, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    resultado = landmarker.detect_for_video(mp_image, ultimo_timestamp_ms)

    erros_postura = []
    tronco_errado = False
    joelho_errado = False
    feedback_status = "Aguardando deteccao..."
    cor_status = (0, 255, 255)

    if resultado.pose_landmarks and len(resultado.pose_landmarks) > 0:
        lms = resultado.pose_landmarks[0]

        ombro_e, vis_oe = ponto_para_pixel(lms[11], largura, altura)
        anca_e, vis_ae = ponto_para_pixel(lms[23], largura, altura)
        joelho_e, vis_je = ponto_para_pixel(lms[25], largura, altura)
        tornozelo_e, vis_te = ponto_para_pixel(lms[27], largura, altura)

        ombro_d, vis_od = ponto_para_pixel(lms[12], largura, altura)
        anca_d, vis_ad = ponto_para_pixel(lms[24], largura, altura)
        joelho_d, vis_jd = ponto_para_pixel(lms[26], largura, altura)
        tornozelo_d, vis_td = ponto_para_pixel(lms[28], largura, altura)

        score_esq = (vis_ae + vis_je + vis_te) / 3.0
        score_dir = (vis_ad + vis_jd + vis_td) / 3.0

        if score_esq >= score_dir:
            ombro, anca, joelho, tornozelo = ombro_e, anca_e, joelho_e, tornozelo_e
            lado_usado = "ESQ"
        else:
            ombro, anca, joelho, tornozelo = ombro_d, anca_d, joelho_d, tornozelo_d
            lado_usado = "DIR"

        ang_joelho = calcular_angulo_3_pontos(anca, joelho, tornozelo)
        ang_tronco = calcular_angulo_3_pontos(ombro, anca, joelho)

        # 1) Checa inclinação excessiva do tronco durante o movimento
        if ang_tronco < 65.0:
            tronco_errado = True
            erros_postura.append(f"TRONCO INCLINADO ({ang_tronco:.0f} deg)")

        # 2) Checa fechamento excessivo dos joelhos (valgo) quando ambos estão visíveis
        if vis_ae > 0.5 and vis_ad > 0.5 and vis_je > 0.5 and vis_jd > 0.5:
            larg_quadril = abs(anca_e[0] - anca_d[0])
            larg_joelhos = abs(joelho_e[0] - joelho_d[0])
            if larg_quadril > 20 and larg_joelhos < larg_quadril * 0.65:
                joelho_errado = True
                erros_postura.append("JOELHOS FECHANDO PARA DENTRO")

        # Atualiza menor ângulo do ciclo atual
        if ang_joelho < 165.0:
            iniciou_descida = True
            if ang_joelho < menor_angulo_joelho:
                menor_angulo_joelho = ang_joelho

        # Máquina de estados + validação de amplitude
        if ang_joelho <= 105.0:
            estado = "AGACHADO"
            desceu_suficiente = True
            erro_amplitude_ciclo = False
            feedback_status = f"Profundidade OK | Joelho: {ang_joelho:.0f} deg"
            cor_status = (0, 255, 0)

        elif ang_joelho >= 160.0:
            if estado == "AGACHADO" and desceu_suficiente:
                repeticoes += 1
                tocar_som_evento("rep")
                feedback_status = f"Rep #{repeticoes} concluida (Min: {menor_angulo_joelho:.0f} deg)"
                cor_status = (0, 255, 0)
            elif iniciou_descida and not desceu_suficiente and menor_angulo_joelho < 150.0:
                # Subiu sem descer o suficiente (amplitude incompleta)
                erro_amplitude_ciclo = True
                erros_postura.append(f"AMPLITUDE CURTA (min {menor_angulo_joelho:.0f} deg)")
                tocar_som_evento("erro")
            else:
                feedback_status = "Posicao inicial OK"
                cor_status = (0, 255, 0)

            estado = "EM_PE"
            iniciou_descida = False
            desceu_suficiente = False
            menor_angulo_joelho = 180.0

        else:
            if not erros_postura:
                feedback_status = f"Em movimento | Joelho: {ang_joelho:.0f} deg"
                cor_status = (0, 255, 255)

        if erros_postura:
            feedback_status = " | ".join(erros_postura)
            cor_status = (0, 0, 255)

        # Cor geral da caixa: vermelha se houver erro de postura, verde se estiver ok
        cor_box = (0, 0, 255) if erros_postura else (0, 255, 0)
        todos_pts = [ombro_e, anca_e, joelho_e, tornozelo_e, ombro_d, anca_d, joelho_d, tornozelo_d]
        xs = [p[0] for p in todos_pts]
        ys = [p[1] for p in todos_pts]
        x1, y1 = max(0, min(xs) - 25), max(0, min(ys) - 35)
        x2, y2 = min(largura - 1, max(xs) + 25), min(altura - 1, max(ys) + 25)
        cv2.rectangle(frame, (x1, y1), (x2, y2), cor_box, 3 if erros_postura else 2)

        # Segmentos: tronco fica vermelho se inclinado demais; perna fica vermelha se joelhos fecharem
        cor_tronco = (0, 0, 255) if tronco_errado else (255, 200, 0)
        cor_perna = (0, 0, 255) if joelho_errado else (0, 255, 255)

        cv2.line(frame, ombro, anca, cor_tronco, 4 if tronco_errado else 2)
        cv2.line(frame, anca, joelho, cor_perna, 4 if joelho_errado else 3)
        cv2.line(frame, joelho, tornozelo, cor_perna, 4 if joelho_errado else 3)

        for idx_p, pt in enumerate([ombro, anca, joelho, tornozelo]):
            cor_pt = (0, 0, 255) if (idx_p == 2 or erros_postura) else (0, 255, 0)
            cv2.circle(frame, pt, 6, cor_pt, -1)

        cv2.putText(
            frame,
            f"Joelho ({lado_usado}): {ang_joelho:.0f} deg",
            (joelho[0] + 10, joelho[1]),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 255) if erros_postura else (255, 255, 255),
            2,
        )

    # Painel superior
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (largura, 88), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    pausa_tag = " [PAUSADO]" if pausado else ""
    cv2.putText(
        frame,
        f"Reps: {repeticoes} | Estado: {estado}{pausa_tag}",
        (20, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (0, 255, 0),
        2,
    )
    cv2.putText(
        frame,
        feedback_status,
        (20, 64),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        cor_status,
        2,
    )

    # Banner inferior de alerta quando a posição está errada
    if erros_postura:
        cv2.rectangle(frame, (0, altura - 48), (largura, altura), (0, 0, 180), -1)
        cv2.putText(
            frame,
            f"POSICAO ERRADA: {' / '.join(erros_postura)}",
            (20, altura - 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
        )

    cv2.imshow("gymPosture - Avaliacao de Postura", frame)

    tecla = cv2.waitKey(25) & 0xFF
    if tecla == ord("q"):
        break
    elif tecla == ord("p"):
        pausado = not pausado
    elif tecla == ord("r"):
        repeticoes = 0
        estado = "EM_PE"
        iniciou_descida = False
        desceu_suficiente = False
        erro_amplitude_ciclo = False
        menor_angulo_joelho = 180.0
        print("Contador zerado.")

cap.release()
landmarker.close()
cv2.destroyAllWindows()