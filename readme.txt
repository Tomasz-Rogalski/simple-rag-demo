Example RAG demo project with basic html, using Google Gemini.

How to run:
1. Add lacking variables to .env file
2. Build docker container with "docker build -t rag-demo ." inside app dir
3. Type "docker run -p 5000:5000 --env-file .env rag-demo" to run container
4. defaul url for app is " http://localhost:5000"