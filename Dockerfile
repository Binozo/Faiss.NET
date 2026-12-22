FROM alpine:3.25 AS faiss-builder

RUN apk add --no-cache \
    cmake \
    g++ \
    make \
    openblas-dev \
    lapack-dev \
    git

WORKDIR /build

COPY faiss ./faiss
COPY patches/faiss ./patches/faiss
RUN git apply --ignore-whitespace --directory=faiss patches/faiss/*.patch

WORKDIR /build/faiss
RUN cmake -B build . \
    -DFAISS_ENABLE_C_API=ON \
    -DBUILD_SHARED_LIBS=ON \
    -DFAISS_ENABLE_GPU=OFF \
    -DFAISS_OPT_LEVEL=dd \
    -DFAISS_USE_LTO=ON \
    -DFAISS_ENABLE_MKL=OFF \
    -DFAISS_ENABLE_PYTHON=OFF \
    -DBUILD_TESTING=OFF \
    -DFAISS_ENABLE_EXTRAS=OFF \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON \
    -DCMAKE_INSTALL_RPATH='$ORIGIN'

RUN make -C build -j $(nproc) faiss_c

FROM mcr.microsoft.com/dotnet/sdk:11.0-alpine3.25-aot AS build
ARG TARGETARCH
WORKDIR /server

COPY Directory.Build.props Directory.Build.targets ./

COPY src/Faiss.Linux/Faiss.Linux.csproj src/Faiss.Linux/

COPY src/Faiss.Core/Faiss.csproj src/Faiss.Core/
COPY src/Faiss.Interop/Faiss.Interop.csproj src/Faiss.Interop/
COPY src/Faiss.Cpu/Faiss.Cpu.csproj src/Faiss.Cpu/

COPY src/Faiss.Server/Faiss.Server.csproj src/Faiss.Server/
RUN dotnet restore src/Faiss.Server/Faiss.Server.csproj -a $TARGETARCH -p:FaissRuntime=Linux -p:FaissBackend=Cpu -p:ContinuousIntegrationBuild=true

COPY src/Faiss.Linux/ src/Faiss.Linux/

COPY src/Faiss.Core/ src/Faiss.Core/
COPY src/Faiss.Interop/ src/Faiss.Interop/
COPY src/Faiss.Cpu/ src/Faiss.Cpu/

COPY src/Faiss.Server/ src/Faiss.Server/

RUN dotnet publish src/Faiss.Server/Faiss.Server.csproj -c Release -a $TARGETARCH -p:FaissRuntime=Linux -p:FaissBackend=Cpu -p:ContinuousIntegrationBuild=true -p:CopyOutputSymbolsToPublishDirectory=false -warnaserror:MSB9008 --no-restore -o /server/app

FROM mcr.microsoft.com/dotnet/runtime-deps:11.0-alpine3.25 AS final

RUN apk add --no-cache libgomp openblas

WORKDIR /app
COPY --from=build /server/app .
COPY --from=faiss-builder /build/faiss/build/c_api/libfaiss_c.so /build/faiss/build/faiss/libfaiss.so ./

RUN mkdir -p /app/data && chown $APP_UID /app/data
VOLUME /app/data

USER $APP_UID
EXPOSE 8080
ENTRYPOINT ["./Faiss.NET.Server"]