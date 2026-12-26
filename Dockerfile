# Stage 1: Build the React 19 PWA Dashboard (same-origin /api)
FROM node:20-alpine AS client-builder
WORKDIR /app/client
COPY client/package*.json ./
RUN npm ci
COPY client/ ./
ARG VITE_API_BASE_URL="/api"
ENV VITE_API_BASE_URL=$VITE_API_BASE_URL
RUN npm run build

# Stage 2: Express 5 API + Built React Dashboard (single Render Web Service URL)
FROM node:20-alpine
WORKDIR /app
COPY server/package*.json ./
RUN npm ci --omit=dev
COPY server/index.js ./
COPY server/models/ ./models/
COPY --from=client-builder /app/client/dist ./public

ENV NODE_ENV=production \
    PORT=10000

EXPOSE 10000

CMD ["node", "index.js"]
