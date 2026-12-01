# AssistantGymFit (`gymPosture`)

Aplicação em Python para monitoramento de postura e contagem de repetições em exercícios físicos em vídeo, com foco atual na análise de **agachamentos** utilizando **OpenCV**, **NumPy** e **MediaPipe (`PoseLandmarker`)**.

**Autores:** Diogo Cruz e Nashca Janvier

---

## Sobre o Projeto e Processo de Aprendizado

Trabalhar com Python e visão computacional foi uma experiência nova para a dupla. Ao longo do desenvolvimento, testamos diferentes abordagens (incluindo testes iniciais de ambiente, detectores em cascata, leitura de vídeo local e análises de ângulo/visão), consolidando a versão atual focada no **agachamento** com detecção de pontos anatômicos, cálculo angular, máquina de estados (`EM_PE` / `AGACHADO`) e destaque visual e sonoro de erros posturais.

O versionamento do código foi realizado no Git durante as etapas do projeto. Este `README.md` reúne a documentação necessária para execução, localização do modelo pré-treinado e transparência quanto ao uso de Inteligência Artificial Generativa.

---

## Modelo / Checkpoint da Rede Neural Utilizada

Este projeto **não treina uma rede neural própria**; ele utiliza o modelo pré-treinado oficial do **MediaPipe Pose Landmarker** (`pose_landmarker_lite.task`):

* **Arquivo do modelo:** `pose_landmarker_lite.task` (posicionado na pasta raiz do projeto, ao lado de `trackerSquat.py`).
* **Download / origem oficial do checkpoint:**  
  `https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task`
* **Documentação oficial:**  
  `https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker`

---

## Links do Projeto

* **Dataset / Vídeos de teste:** `https://drive.google.com/drive/folders/18qDoGSy1dHnBYVNT4AwcVLW2okZEtPx9?usp=drive_link`
* **Apresentação (Google Slides / Google Presentation):** `https://docs.google.com/presentation/d/1hcfKYp4R7HGKMOIP2lzJXAfeKzsFw90WDQ_E1qUved0/edit?slide=id.gc6f73a04f_0_25#slide=id.gc6f73a04f_0_25`
* **Vídeo demonstrativo (YouTube):** `https://youtu.be/9_beRvbfnsE?is=O-LMQtTqImI78RIN`

---

## Como Executar

1. Crie e ative um ambiente virtual Python (`.venv`) no Windows
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1

## Instale as bibliotecas necessárias
pip install opencv-contrib-python mediapipe numpy  

## Execute o programa
python trackerSquat.py

## Controles na janela de exibição
p: pausar ou continuar a reprodução do vídeo
r: zerar o contador de repetições e reiniciar os estados
q: encerrar a execução e fechar a janela

