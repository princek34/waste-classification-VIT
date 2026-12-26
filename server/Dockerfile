FROM node:20-alpine

WORKDIR /app

COPY package*.json ./
RUN npm ci --omit=dev

COPY index.js ./
COPY models/ ./models/

ENV NODE_ENV=production \
    PORT=10000

EXPOSE 10000

CMD ["node", "index.js"]
