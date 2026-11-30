import numpy as np
import platform
import time
import cv2

if platform.system() == "Windows":
    import winsound

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Erro: Não foi possível acessar a webcam.")
    exit()

# Classificador clássico de corpo inteiro embutido no OpenCV
body_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_fullbody.xml"
)

if body_cascade.empty():
    print("Erro: Não foi possível carregar haarcascade_fullbody.xml.")
    exit()

y_topo = None
y_fundo = None
estado = "EM_CIMA"
repeticoes = 0
desceu_suficiente = False
aviso_texto = ""
ultimo_som = 0.0
cooldown_som = 1.5


def emitir_bip():
    """Toca um som do sistema de forma não bloqueante no Windows."""
    global ultimo_som
    agora = time.time()
    if agora - ultimo_som < cooldown_som:
        return
    ultimo_som = agora

    if platform.system() == "Windows":
        winsound.PlaySound(
            "SystemAsterisk",
            winsound.SND_ALIAS | winsound.SND_ASYNC,
        )
    else:
        print("\a", end="", flush=True)


def desenhar_painel(frame, reps, estado_atual, aviso, y_ini, y_lim):
    """Exibe contador de repetições, estado e avisos na parte superior."""
    largura = frame.shape[1]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (largura, 85), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    cv2.putText(
        frame,
        f"Repeticoes: {reps} | Estado: {estado_atual}",
        (20, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 255, 0),
        2,
    )

    if aviso:
        cv2.putText(
            frame,
            aviso,
            (20, 62),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 165, 255),
            2,
        )
    elif y_ini is not None and y_lim is not None:
        cv2.putText(
            frame,
            f"Topo Y: {y_ini} | Alvo Descida Y >= {y_lim} | [c] Calibrar [r] Zerar",
            (20, 62),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (220, 220, 220),
            1,
        )
    else:
        cv2.putText(
            frame,
            "Fique de corpo inteiro na camera e aperte 'c' para calibrar",
            (20, 62),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (0, 255, 255),
            1,
        )


print("Controles: 'c' = calibrar topo | 'r' = resetar | 'q' = sair")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Erro ao capturar o frame.")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # minSize maior porque um corpo inteiro ocupa mais pixels que um rosto
    bodies = body_cascade.detectMultiScale(
        blurred,
        scaleFactor=1.05,
        minNeighbors=3,
        minSize=(80, 160),
    )

    aviso_texto = ""

    for (x, y, w, h) in bodies:
        centro_x = x + w // 2
        centro_y = y + h // 2

        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.circle(frame, (centro_x, centro_y), 5, (0, 0, 255), -1)

        if y_topo is not None and y_fundo is not None:
            cv2.line(frame, (0, y_fundo), (frame.shape[1], y_fundo), (255, 255, 0), 2)

            if centro_y >= y_fundo:
                estado = "EM_BAIXO"
                desceu_suficiente = True

            elif centro_y <= y_topo + 15 and estado == "EM_BAIXO" and desceu_suficiente:
                repeticoes += 1
                estado = "EM_CIMA"
                desceu_suficiente = False
                emitir_bip()

            elif centro_y > y_topo + 25 and estado == "EM_CIMA":
                aviso_texto = "Desca mais para validar a repeticao"

    desenhar_painel(frame, repeticoes, estado, aviso_texto, y_topo, y_fundo)
    cv2.imshow("Contador de Exercicios - Corpo Inteiro", frame)

    tecla = cv2.waitKey(1) & 0xFF
    if tecla == ord("q"):
        break
    elif tecla == ord("c") and len(bodies) > 0:
        (bx, by, bw, bh) = bodies[0]
        y_topo = by + bh // 2
        y_fundo = y_topo + 60
        estado = "EM_CIMA"
        desceu_suficiente = False
        aviso_texto = ""
        print(f"Calibrado! Topo Y={y_topo}, Fundo alvo Y={y_fundo}")
    elif tecla == ord("r"):
        repeticoes = 0
        estado = "EM_CIMA"
        desceu_suficiente = False
        aviso_texto = ""
        print("Contador zerado.")

cap.release()
cv2.destroyAllWindows()