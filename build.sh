#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
: "${ANDROID_SDK_ROOT:=${ANDROID_HOME:-}}"
BT="${BUILD_TOOLS:-$ANDROID_SDK_ROOT/build-tools/35.0.0}"
JAR="${ANDROID_JAR:-$ANDROID_SDK_ROOT/platforms/android-35/android.jar}"
export ANDROID_NDK_ROOT="${ANDROID_NDK_ROOT:-$ANDROID_SDK_ROOT/ndk/28.2.13676358}"
export PATH="$JAVA_HOME/bin:$PATH"
export HOME="$PWD/build/localhome"
mkdir -p build/localhome
./native.sh
SRC=app/src/main
"$BT/aapt2" compile --dir "$SRC/res" -o build/resources.zip
"$BT/aapt2" link -I "$JAR" --manifest "$SRC/AndroidManifest.xml" -o build/base.apk \
    -A "$SRC/assets" --min-sdk-version 34 --target-sdk-version 35 build/resources.zip
# Use a fresh class directory so renamed or deleted classes cannot enter the APK.
TMP=$(mktemp -d "$PWD/build/classes.XXXXXX")
javac --release 11 -encoding UTF-8 -classpath "$JAR" -d "$TMP" $(find "$SRC/java" -type f -name '*.java')
jar cf build/classes.jar -C "$TMP" .
"$BT/d8" --release --min-api 34 --lib "$JAR" --output build build/classes.jar
(cd build && zip -q base.apk classes.dex lib/arm64-v8a/*.so)
"$BT/zipalign" -f -P 16 4 build/base.apk build/aligned.apk
KEY="${FOLDLIGHT_KEY:-$PWD/build/local.p12}"
if [ ! -f "$KEY" ]; then
    keytool -genkeypair -keystore "$KEY" -storetype PKCS12 -alias foldlight -keyalg RSA -keysize 3072 \
        -validity 10000 -storepass:env FOLDLIGHT_PASSWORD -dname "CN=Foldlight local build"
fi
"$BT/apksigner" sign --ks "$KEY" --ks-pass env:FOLDLIGHT_PASSWORD --ks-key-alias foldlight \
   --out build/Foldlight.apk build/aligned.apk
"$BT/apksigner" verify --verbose --print-certs build/Foldlight.apk
"$BT/zipalign" -c -P 16 4 build/Foldlight.apk
sha256sum build/Foldlight.apk
