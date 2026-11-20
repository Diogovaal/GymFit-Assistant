import numpy as np
import cv2

# Inicializa a câmera
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Erro: Não foi possível acessar a webcam.")
    exit()

print("Câmera aberta! Pressione 'q' para sair e fechar as janelas.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Erro ao capturar o frame.")
        break
    
    # --- NOVIDADE DA ETAPA 2 ---
    
    # 1. Conversão para Escala de Cinza
    # O OpenCV lê as cores como BGR (Blue, Green, Red). 
    # cv2.cvtColor transforma os 3 canais de cor em apenas 1 canal de intensidade (preto a branco).
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # 2. Aplicação de Filtro de Desfoque (Gaussian Blur)
    # Suaviza a imagem removendo ruídos digitais (aqueles "pontinhos" ou granulações da câmera).
    # (5, 5) é o tamanho da matriz do filtro (deve ser número ímpar) e 0 é o desvio padrão.
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # ---------------------------
    
    # Exibimos duas janelas lado a lado para você ver a diferença:
    cv2.imshow("Video Original (Colorido)", frame)
    cv2.imshow("Video Processado (Cinza + Blur)", blurred)
    
    # Fecha se apertar 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()