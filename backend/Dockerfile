FROM eclipse-temurin:17-jdk-jammy AS builder

WORKDIR /build
COPY pom.xml ./
COPY .mvn/ .mvn/
COPY mvnw mvnw.cmd ./
RUN --mount=type=cache,target=/root/.m2 ./mvnw dependency:go-offline -q

COPY src/ src/
RUN --mount=type=cache,target=/root/.m2 ./mvnw package -q -DskipTests

FROM eclipse-temurin:17-jre-jammy

WORKDIR /app
COPY --from=builder /build/target/*.jar app.jar

EXPOSE 8080

HEALTHCHECK --interval=15s --timeout=5s --retries=5 \
    CMD curl -f http://localhost:8080/login || exit 1

ENTRYPOINT ["java", "-jar", "app.jar"]
