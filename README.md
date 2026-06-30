Titanic FastAPI Service

Проект выполнен в рамках производственной практики.

Микросервис реализован на FastAPI и предоставляет REST API для выполнения предсказаний заранее обученной модели машинного обучения.

Запуск

docker build -t titanic-fastapi-service .
docker run -p 8000:8000 titanic-fastapi-service


После запуска документация API доступна по адресу:

http://localhost:8000/docs


Основные эндпоинты:

GET /health — проверка работоспособности сервиса.
POST /predict — получение предсказания модели.
