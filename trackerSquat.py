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

caminho_video = "agachamento.mp4"
caminho_modelo = "pose_landmarker_lite.task"

if not os.path.exists(caminho_modelo):
    print(f"Erro: Modelo '{caminho_modelo}' não encontrado na pasta do projeto.")
    print("Baixe o pose_landmarker_lite.task e coloque ao lado do script.")
    exit()

cap = cv2.VideoCapture(caminho_video)
if not cap.isOpened():
    print(f"Erro: Não foi possível abrir o vídeo '{caminho_video}'.")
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
    """Calcula o ângulo interno (em graus) no vértice 'p_b' usando vetores com NumPy."""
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
desceu_suficiente = False

feedback = "Aguardando detecção de pose no vídeo..."
cor_feedback = (0, 255, 255)

pausado = False
ultimo_frame = None
ultimo_som = 0.0
cooldown_som = 1.5
frame_idx = 0
ultimo_timestamp_ms = -1


def emitir_bip():
    """Toca som do sistema sem bloquear a reprodução do vídeo."""
    global ultimo_som
    agora = time.time()
    if agora - ultimo_som < cooldown_som:
        return
    ultimo_som = agora
    if platform.system() == "Windows":
        winsound.PlaySound("SystemAsterisk", winsound.SND_ALIAS | winsound.SND_ASYNC)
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

        todos_pts = [ombro_e, anca_e, joelho_e, tornozelo_e, ombro_d, anca_d, joelho_d, tornozelo_d]
        xs = [p[0] for p in todos_pts]
        ys = [p[1] for p in todos_pts]
        x1, y1 = max(0, min(xs) - 25), max(0, min(ys) - 35)
        x2, y2 = min(largura - 1, max(xs) + 25), min(altura - 1, max(ys) + 25)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        cv2.line(frame, ombro, anca, (255, 200, 0), 2)
        cv2.line(frame, anca, joelho, (0, 255, 255), 3)
        cv2.line(frame, joelho, tornozelo, (0, 255, 255), 3)

        for idx_p, pt in enumerate([ombro, anca, joelho, tornozelo]):
            cor_pt = (0, 0, 255) if idx_p == 2 else (0, 255, 0)
            cv2.circle(frame, pt, 6, cor_pt, -1)

        ang_joelho = calcular_angulo_3_pontos(anca, joelho, tornozelo)
        ang_tronco = calcular_angulo_3_pontos(ombro, anca, joelho)

        if ang_joelho < menor_angulo_joelho:
            menor_angulo_joelho = ang_joelho

        cv2.putText(
            frame,
            f"Joelho ({lado_usado}): {ang_joelho:.0f} deg",
            (joelho[0] + 10, joelho[1]),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
        )

        tronco_inclinado_demais = ang_tronco < 65.0

        if ang_joelho <= 105.0:
            estado = "AGACHADO"
            desceu_suficiente = True
            if tronco_inclinado_demais:
                feedback = f"Tronco inclinado ({ang_tronco:.0f} deg) | Joelho: {ang_joelho:.0f} deg"
                cor_feedback = (0, 0, 255)
            else:
                feedback = f"Profundidade boa! Joelho: {ang_joelho:.0f} deg"
                cor_feedback = (0, 255, 0)

        elif ang_joelho >= 160.0:
            if estado == "AGACHADO" and desceu_suficiente:
                repeticoes += 1
                emitir_bip()
                feedback = f"Rep #{repeticoes} validada! (Min joelho: {menor_angulo_joelho:.0f} deg)"
                cor_feedback = (0, 255, 0)
            elif estado == "EM_PE" and menor_angulo_joelho < 155.0:
                feedback = f"Amplitude curta (min: {menor_angulo_joelho:.0f} deg) - desca mais"
                cor_feedback = (0, 165, 255)
            else:
                if not tronco_inclinado_demais:
                    feedback = "Postura OK - pronto para agachar"
                    cor_feedback = (0, 255, 0)
                else:
                    feedback = f"Atencao ao tronco ({ang_tronco:.0f} deg)"
                    cor_feedback = (0, 165, 255)

            estado = "EM_PE"
            desceu_suficiente = False
            menor_angulo_joelho = 180.0

        else:
            if tronco_inclinado_demais:
                feedback = f"Cuidado: nao incline tanto o tronco ({ang_tronco:.0f} deg)"
                cor_feedback = (0, 0, 255)
            elif estado == "EM_PE":
                feedback = f"Descendo... Joelho: {ang_joelho:.0f} deg"
                cor_feedback = (0, 255, 255)

    else:
        feedback = "Corpo nao detetado no frame"
        cor_feedback = (0, 165, 255)

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (largura, 84), (20, 20, 20), -1)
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
        feedback,
        (20, 62),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.56,
        cor_feedback,
        2,
    )

    cv2.imshow("gymPosture - PoseLandmarker + Angulo", frame)

    tecla = cv2.waitKey(25) & 0xFF
    if tecla == ord("q"):
        break
    elif tecla == ord("p"):
        pausado = not pausado
    elif tecla == ord("r"):
        repeticoes = 0
        estado = "EM_PE"
        desceu_suficiente = False
        menor_angulo_joelho = 180.0
        print("Contador zerado.")

cap.release()
landmarker.close()
cv2.destroyAllWindows()


#--from engine.pose_detection import PoseDetection

#cap = cv.VideoCapture("videos/Agachamento.mp4")

#while True:
 #   ret, frame = cap.read()
  #  if not ret:
   #     break

    #cv.imshow("frame", frame)
    #key = cv.waitKey(1)
    #if key == 27: 
     #   break 

