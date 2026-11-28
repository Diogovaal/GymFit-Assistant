import numpy as np
import cv2

# Inicializa a câmera
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Erro: Não foi possível acessar a webcam.")
    exit()


# Carrega o modelo pré-treinado de detecção frontal de rosto do próprio OpenCV
# cv2.data.haarcascades aponta para a pasta onde o OpenCV guarda esses arquivos XML
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# Verifica se o arquivo XML carregou corretamente
if face_cascade.empty():
    print("Erro: Não foi possível carregar o classificador Haar Cascade.")
    exit()

# ---------------------------

print("Detecção ativa! Pressione 'q' para sair.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Erro ao capturar o frame.")
        break

    # Etapa 2: Cinza + Blur
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # --- DETECÇÃO DO ROSTO ---
    # detectMultiScale procura rostos em vários tamanhos na imagem
    # scaleFactor=1.1: reduz a imagem em 10% a cada passo para achar rostos perto/longe
    # minNeighbors=5: exige pelo menos 5 detecções vizinhas para confirmar um rosto (evita falsos positivos)
    # minSize=(80, 80): ignora coisas pequenas demais (menor que 80x80 pixels)
    faces = face_cascade.detectMultiScale(
        blurred,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(80, 80),
    )

    # 'faces' é uma lista de retângulos: cada item tem (x, y, w, h)
    # x, y = canto superior esquerdo do rosto
    # w, h = largura (width) e altura (height) do retângulo
    for (x, y, w, h) in faces:
        # Desenha um retângulo verde ao redor do rosto no 'frame' colorido
        # (0, 255, 0) é verde no padrão BGR; 2 é a espessura da linha
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        # Calcula o centro do rosto para termos um ponto de referência único
        centro_x = x + w // 2
        centro_y = y + h // 2

        # Desenha uma bolinha vermelha no centro do rosto
        cv2.circle(frame, (centro_x, centro_y), 5, (0, 0, 255), -1)

        # Escreve as coordenadas Y do topo e do centro perto do rosto
        cv2.putText(
            frame,
            f"Y_topo: {y} | CentroY: {centro_y}",
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            2,
        )

    # Exibe o resultado no frame colorido
    cv2.imshow("Monitor de Postura - Deteccao", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()