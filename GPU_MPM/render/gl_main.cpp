#include <GL/glew.h>
#include <GL/freeglut.h>

#include "app/Benchmark.h"
#include "core/Simulator.h"
#include "kernels/cuda_tools.h"
#include "render/CudaGlParticleBuffers.h"
#include "render/gl_texture.h"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>

namespace {

struct Matrix4 {
    float values[16]{};
};

Matrix4 identityMatrix() {
    Matrix4 result{};
    result.values[0] = 1;
    result.values[5] = 1;
    result.values[10] = 1;
    result.values[15] = 1;
    return result;
}

Matrix4 multiply(const Matrix4& left, const Matrix4& right) {
    Matrix4 result{};
    for (int column = 0; column < 4; ++column)
        for (int row = 0; row < 4; ++row)
            for (int k = 0; k < 4; ++k)
                result.values[column * 4 + row] +=
                    left.values[k * 4 + row] * right.values[column * 4 + k];
    return result;
}

Matrix4 translation(const float x, const float y, const float z) {
    Matrix4 result = identityMatrix();
    result.values[12] = x;
    result.values[13] = y;
    result.values[14] = z;
    return result;
}

Matrix4 rotationX(const float degrees) {
    constexpr float pi = 3.14159265358979323846f;
    const float angle = degrees * pi / 180.0f;
    const float cosine = std::cos(angle);
    const float sine = std::sin(angle);
    Matrix4 result = identityMatrix();
    result.values[5] = cosine;
    result.values[6] = sine;
    result.values[9] = -sine;
    result.values[10] = cosine;
    return result;
}

Matrix4 rotationY(const float degrees) {
    constexpr float pi = 3.14159265358979323846f;
    const float angle = degrees * pi / 180.0f;
    const float cosine = std::cos(angle);
    const float sine = std::sin(angle);
    Matrix4 result = identityMatrix();
    result.values[0] = cosine;
    result.values[2] = -sine;
    result.values[8] = sine;
    result.values[10] = cosine;
    return result;
}

Matrix4 perspective(const float fovDegrees, const float aspect,
    const float nearPlane, const float farPlane) {
    constexpr float pi = 3.14159265358979323846f;
    const float inverseTan = 1.0f / std::tan(fovDegrees * pi / 360.0f);
    Matrix4 result{};
    result.values[0] = inverseTan / aspect;
    result.values[5] = inverseTan;
    result.values[10] = (farPlane + nearPlane) / (nearPlane - farPlane);
    result.values[11] = -1;
    result.values[14] = (2 * farPlane * nearPlane) / (nearPlane - farPlane);
    return result;
}

MPMSimulator simulator;
CudaGlParticleBuffers particleBuffers;
PNGTexture particleTexture;

bool stopped = true;
bool particleBuffersDirty = false;
int windowWidth = 1080;
int windowHeight = 1080;
int previousMouseX = 0;
int previousMouseY = 0;
bool rotating = false;
float rotationPitch = 0;
float rotationYaw = 90;
float translationX = 0;
float translationY = 0;
float translationZ = 1.2f;
float cflTime = 0;
float preprocessTime = 0;
float simulationTime = 0;

Matrix4 currentMvp() {
    const Matrix4 projection = perspective(45.0f,
        static_cast<float>(windowWidth) / static_cast<float>(windowHeight), 0.001f, 500.0f);
    Matrix4 modelView = translation(0, 0, -3);
    modelView = multiply(modelView, translation(translationX, translationY, translationZ));
    modelView = multiply(modelView, rotationX(rotationPitch));
    modelView = multiply(modelView, rotationY(rotationYaw));
    modelView = multiply(modelView, translation(-0.5f, -0.5f, -0.5f));
    return multiply(projection, modelView);
}

void updateWindowTitle() {
    static int frames = 0;
    static int previousTime = glutGet(GLUT_ELAPSED_TIME);
    ++frames;
    const int now = glutGet(GLUT_ELAPSED_TIME);
    if (now - previousTime < 500)
        return;

    const float fps = 1000.0f * frames / static_cast<float>(now - previousTime);
    std::ostringstream title;
    title << "GPU MPM | " << fps << " FPS | CFL " << cflTime
        << " ms | preprocess " << preprocessTime
        << " ms | simulation " << simulationTime
        << " ms | " << (sizeof(T) == sizeof(float) ? "float" : "double");
    glutSetWindowTitle(title.str().c_str());
    frames = 0;
    previousTime = now;
}

void display() {
    if (!stopped) {
        simulator.simulateStick(&cflTime, &preprocessTime, &simulationTime);
        particleBuffersDirty = true;
    }
    if (particleBuffersDirty) {
        particleBuffers.update(*simulator.getModelParticlePtr(0));
        particleBuffersDirty = false;
    }

    glViewport(0, 0, windowWidth, windowHeight);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glEnable(GL_DEPTH_TEST);
    glDepthMask(GL_TRUE);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    glEnable(GL_PROGRAM_POINT_SIZE);
    const Matrix4 mvp = currentMvp();
    particleBuffers.draw(particleTexture.get_texture(), mvp.values);
    glDisable(GL_PROGRAM_POINT_SIZE);
    glDisable(GL_BLEND);

    updateWindowTitle();
    glutSwapBuffers();
}

void idle() {
    glutPostRedisplay();
}

void reshape(const int width, const int height) {
    windowWidth = width;
    windowHeight = height > 0 ? height : 1;
}

void keyboard(const unsigned char key, int, int) {
    switch (key) {
    case ' ':
        stopped = !stopped;
        break;
    case 'w': translationZ += 0.01f; break;
    case 's': translationZ -= 0.01f; break;
    case 'a': translationX += 0.01f; break;
    case 'd': translationX -= 0.01f; break;
    case 'q': translationY -= 0.01f; break;
    case 'e': translationY += 0.01f; break;
    case 27: glutLeaveMainLoop(); break;
    default: break;
    }
}

void mouse(const int button, const int state, const int x, const int y) {
    if (button == GLUT_LEFT_BUTTON)
        rotating = state == GLUT_DOWN;
    previousMouseX = x;
    previousMouseY = y;
}

void motion(const int x, const int y) {
    if (rotating) {
        rotationPitch += static_cast<float>(y - previousMouseY) / 5.0f;
        rotationYaw += static_cast<float>(x - previousMouseX) / 5.0f;
    }
    previousMouseX = x;
    previousMouseY = y;
}

void closeWindow() {
    particleBuffers.shutdown();
}

void initializeGraphics() {
    CUDA_SAFE_CALL(cudaSetDevice(0));
    glewExperimental = GL_TRUE;
    const GLenum glewStatus = glewInit();
    if (glewStatus != GLEW_OK) {
        std::cerr << "GLEW initialization failed: " << glewGetErrorString(glewStatus) << std::endl;
        std::exit(1);
    }

    const std::string texturePath = std::string(gmpm_ASSETS_DIR) + "sample/ball32.png";
    if (!particleTexture.loadPNG(texturePath.c_str()))
        std::exit(1);

    simulator.build(typem);
    particleBuffers.initialize(simulator.numParticle);
    particleBuffers.update(*simulator.getModelParticlePtr(0));
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 3 && (std::string(argv[1]) == "--benchmark" ||
        std::string(argv[1]) == "--diagnose")) {
        const int steps = std::atoi(argv[2]);
        if (steps <= 0) {
            std::cerr << "benchmark steps must be a positive integer" << std::endl;
            return 1;
        }
        return runBenchmark(simulator, steps, std::string(argv[1]) == "--diagnose");
    }

    glutInit(&argc, argv);
    glutInitContextVersion(3, 3);
    glutInitContextProfile(GLUT_CORE_PROFILE);
    glutInitDisplayMode(GLUT_DEPTH | GLUT_DOUBLE | GLUT_RGBA);
    glutInitWindowPosition(0, 0);
    glutInitWindowSize(windowWidth, windowHeight);
    glutCreateWindow("GPU MPM");
    glutSetOption(GLUT_ACTION_ON_WINDOW_CLOSE, GLUT_ACTION_GLUTMAINLOOP_RETURNS);

    initializeGraphics();
    glutDisplayFunc(display);
    glutReshapeFunc(reshape);
    glutKeyboardFunc(keyboard);
    glutMouseFunc(mouse);
    glutMotionFunc(motion);
    glutIdleFunc(idle);
    glutCloseFunc(closeWindow);
    glutMainLoop();

    particleBuffers.shutdown();
    return 0;
}
