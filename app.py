import numpy as np
import platform
import time
import cv2

# Importa winsound apenas se estiver no Windows para emitir bipes sem instalar nada extra
if platform.system() == "Windows":
    import winsound

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Erro: Não foi possível acessar a webcam.")
    exit()

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

if face_cascade.empty():
    print("Erro: Não foi possível carregar o classificador Haar Cascade.")
    exit()

# --- VARIÁVEIS DE CONTROLE ---
y_referencia = None
inicio_ma_postura = None
tolerancia_px = 35
tempo_limite_seg = 2.0
ultimo_alerta_som = 0.0     # Guarda o horário do último bipe
intervalo_som_seg = 3.0     # Intervalo mínimo entre bipes (evita som contínuo irritante)
# -----------------------------


def tocar_alerta_sonoro():
    """Emite um aviso sonoro curto sem depender de arquivos externos."""
    if platform.system() == "Windows":
        # Frequência 1000 Hz por 250 milissegundos
        winsound.Beep(1000, 250)
    else:
        # Fallback simples para outros sistemas via terminal
        print("\a", end="", flush=True)


def desenhar_painel(frame, status_texto, cor_status, y_ref, y_atual=None):
    """Desenha uma barra superior escura para facilitar a leitura do status."""
    largura = frame.shape[1]

    # Cria uma cópia para fazer uma faixa semitransparente no topo
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (largura, 75), (25, 25, 25), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    # Texto principal de status
    cv2.putText(
        frame,
        status_texto,
        (20, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        cor_status,
        2,
    )

    # Linha secundária com informações técnicas úteis para apresentação
    if y_ref is not None and y_atual is not None:
        info = f"Ref Y: {y_ref} | Atual Y: {y_atual} | Limite: {y_ref + tolerancia_px}"
    elif y_ref is not None:
        info = f"Ref Y: {y_ref} | Rosto nao detectado no momento"
    else:
        info = "Teclas: [c] Calibrar postura reta | [r] Resetar | [q] Sair"

    cv2.putText(
        frame,
        info,
        (20, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (220, 220, 220),
        1,
    )


print("Controles: 'c' = calibrar | 'r' = resetar | 'q' = sair")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Erro ao capturar o frame.")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    faces = face_cascade.detectMultiScale(
        blurred,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(80, 80),
    )

    status_texto = "Aguardando calibracao (aperte 'c')"
    cor_status = (0, 255, 255)  # Amarelo
    centro_y_atual = None

    for (x, y, w, h) in faces:
        centro_x = x + w // 2
        centro_y = y + h // 2
        centro_y_atual = centro_y

        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.circle(frame, (centro_x, centro_y), 5, (0, 0, 255), -1)

        if y_referencia is not None:
            limite_y = y_referencia + tolerancia_px

            # Linha horizontal amarela/ciano indicando o limite de tolerância
            cv2.line(frame, (0, limite_y), (frame.shape[1], limite_y), (255, 255, 0), 2)

            if centro_y > limite_y:
                if inicio_ma_postura is None:
                    inicio_ma_postura = time.time()

                tempo_curvado = time.time() - inicio_ma_postura

                if tempo_curvado >= tempo_limite_seg:
                    status_texto = f"ALERTA: POSTURA CURVADA ({tempo_curvado:.1f}s)"
                    cor_status = (0, 0, 255)  # Vermelho

                    # Toca o bipe respeitando o intervalo de cooldown
                    agora = time.time()
                    if agora - ultimo_alerta_som >= intervalo_som_seg:
                        ultimo_alerta_som = agora
                        tocar_alerta_sonoro()
                else:
                    status_texto = f"Cuidado com a postura... ({tempo_curvado:.1f}s)"
                    cor_status = (0, 165, 255)  # Laranja
            else:
                inicio_ma_postura = None
                status_texto = "Postura OK"
                cor_status = (0, 255, 0)  # Verde

    desenhar_painel(frame, status_texto, cor_status, y_referencia, centro_y_atual)
    cv2.imshow("Monitor de Postura", frame)

    tecla = cv2.waitKey(1) & 0xFF
    if tecla == ord("q"):
        break
    elif tecla == ord("c") and len(faces) > 0:
        (rx, ry, rw, rh) = faces[0]
        y_referencia = ry + rh // 2
        inicio_ma_postura = None
        print(f"Postura calibrada! Y de referencia = {y_referencia}")
    elif tecla == ord("r"):
        # Permite zerar a calibração durante o teste ou apresentação
        y_referencia = None
        inicio_ma_postura = None
        print("Calibracao resetada.")

cap.release()
cv2.destroyAllWindows()