import cv2
from streamlit import video
from ultralytics import YOLO
import streamlit as st
import numpy as np
import time
import tempfile

st.title('Yolo8 + Streamlit + Opencv')

st.sidebar.header('Меню')

model_name = st.sidebar.selectbox('Выберите модель Yolo', ['yolov8n.pt', 'yolo11n.PT'])
conf_value = st.sidebar.slider('Точность: ', 0.10, 0.95, 0.05)
type_button = st.sidebar.selectbox('Режим работы :', ['Фото', 'Видео', 'Камера'])
start_button = st.sidebar.button('Запустить')

model = YOLO(model_name)
all_classes = list(model.names.values())

select_classes = st.sidebar.multiselect('Выберите классы для детекции' ,
                                        all_classes, default=['person', 'airplane'])
st.sidebar.info(f'выбрано классов : {len(select_classes)}')


def chek_frame(frame):

    result = model(frame, stream=True, conf=conf_value, verbose=True)

    counts = {}

    for i in result:
        for n in i.boxes:
            cls = int(n.cls[0])
            label = model.names[cls]
            conf = round(float(n.conf), 2)
            counts[label] = counts.get(label, 0) + 1

            if label not in select_classes:
                continue

            x, y, w, h = map(int, n.xyxy[0])
            cv2.rectangle(frame, (x, y), (w, h), (0, 255, 0), 2)
            cv2.putText(frame, f'{label}, {conf*100}%',(x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

    return frame, counts

if type_button == 'Foto':
    image_file = st.file_uploader('Загрузите изображения', type=['jpg', 'jpeg', 'png'])
    if image_file and start_button:
        image_bytes = np.asarray(bytearray(image_file.read()), dtype=np.uint8)
        frame = cv2.imdecode(image_bytes, cv2.IMREAD_COLOR)
        frame_classes, counts = chek_frame(frame)
        frame_rjb = cv2.cvtColor(frame_classes, cv2.COLOR_BGR2RGB)
        st.image(frame_rjb, caption='Результат Yolo model', use_column_width=True)
        st.write(f'Обнаружено обьектовЖ: {sum(counts.values())}')
        st.json(counts)
elif type_button == 'Видео':
    video_file = st.file_uploader('Загрузка видео', type=['mp4'])
    if video_file and start_button:
        temp_file = tempfile.NamedTemporaryFile(delete=False)
        temp_file.write(video_file.read())
        cap = cv2.VideoCapture(video_file.name)

        chek_video = st.empty()
        total_counts = {}

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame_classes, counts = chek_frame(frame)
            frame_rjb = cv2.cvtColor(frame_classes, cv2.COLOR_BGR2RGB)
            chek_video.image(frame_rjb)

            for k, v in counts.items():
                total_counts[k] = total_counts.get(k, 0) + v

        cap.release()
        st.write(f'Всего обьктов найдено: {sum(total_counts.values())}')
        st.json(total_counts)
elif type_button == 'Камера' and start_button:
        cap = cv2.VideoCapture(0)
        start_fps = 0
        chek_video = st.empty()
        info_video = st.empty()
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                st.warning('Камера не работаеть!')
                break

            frame_classes, counts = chek_frame(frame)
            end_fps = time.time()
            fps = 1/(end_fps - start_fps) if start_fps != 0 else 0
            start_fps = end_fps

            #FPS
            #Object sum(counts.values())

            cv2.putText(frame_classes, f'FPS: {fps:.2f}', (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.putText(frame_classes, f'Objects: {sum(counts.values())}', (10, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            frame_rjb = cv2.cvtColor(frame_classes, cv2.COLOR_BGR2RGB)
            chek_video.image(frame_rjb)


            info_video.markdown(
                f'FPS: {fps:.2f}, Обьекты: {sum(counts.values())},'
                f' Классы {','.join([f'{k}, {v}'for k, v in counts.items()])}'
            )

        cap.release()

else:
    st.info('Выберите режим, классы и нажмите запустите')


