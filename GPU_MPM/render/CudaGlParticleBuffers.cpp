#include "render/CudaGlParticleBuffers.h"

#include "core/Particles.cuh"
#include "kernels/cuda_tools.h"

#include <cuda_gl_interop.h>

#include <cstdlib>
#include <iostream>
#include <string>

namespace {

GLuint compileShader(const GLenum type, const char* source) {
    const GLuint shader = glCreateShader(type);
    glShaderSource(shader, 1, &source, nullptr);
    glCompileShader(shader);

    GLint compiled = GL_FALSE;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &compiled);
    if (compiled == GL_TRUE)
        return shader;

    GLint logLength = 0;
    glGetShaderiv(shader, GL_INFO_LOG_LENGTH, &logLength);
    std::string log(static_cast<size_t>(logLength), '\0');
    glGetShaderInfoLog(shader, logLength, nullptr, log.data());
    std::cerr << "particle shader compilation failed: " << log << std::endl;
    std::exit(1);
}

GLuint createParticleProgram() {
    static constexpr const char* vertexSource = R"GLSL(
#version 330 core
layout(location = 0) in vec3 particlePosition;
layout(location = 1) in vec4 particleColor;
uniform mat4 modelViewProjection;
out vec4 color;
void main() {
    gl_Position = modelViewProjection * vec4(particlePosition, 1.0);
    gl_PointSize = 6.0;
    color = particleColor;
}
)GLSL";
    static constexpr const char* fragmentSource = R"GLSL(
#version 330 core
in vec4 color;
uniform sampler2D particleTexture;
out vec4 fragmentColor;
void main() {
    vec4 sprite = texture(particleTexture, gl_PointCoord);
    if (sprite.a < 0.5)
        discard;
    fragmentColor = color * sprite;
}
)GLSL";

    const GLuint vertex = compileShader(GL_VERTEX_SHADER, vertexSource);
    const GLuint fragment = compileShader(GL_FRAGMENT_SHADER, fragmentSource);
    const GLuint program = glCreateProgram();
    glAttachShader(program, vertex);
    glAttachShader(program, fragment);
    glLinkProgram(program);
    glDeleteShader(vertex);
    glDeleteShader(fragment);

    GLint linked = GL_FALSE;
    glGetProgramiv(program, GL_LINK_STATUS, &linked);
    if (linked == GL_TRUE)
        return program;

    GLint logLength = 0;
    glGetProgramiv(program, GL_INFO_LOG_LENGTH, &logLength);
    std::string log(static_cast<size_t>(logLength), '\0');
    glGetProgramInfoLog(program, logLength, nullptr, log.data());
    std::cerr << "particle shader link failed: " << log << std::endl;
    std::exit(1);
}

} // namespace

void CudaGlParticleBuffers::initialize(const size_t particleCount) {
    _particleCount = particleCount;

    glGenBuffers(1, &_positionBuffer);
    glBindBuffer(GL_ARRAY_BUFFER, _positionBuffer);
    glBufferData(GL_ARRAY_BUFFER, _particleCount * sizeof(vector3T), nullptr, GL_DYNAMIC_DRAW);

    glGenBuffers(1, &_colorBuffer);
    glBindBuffer(GL_ARRAY_BUFFER, _colorBuffer);
    glBufferData(GL_ARRAY_BUFFER, _particleCount * sizeof(unsigned int), nullptr, GL_DYNAMIC_DRAW);
    glBindBuffer(GL_ARRAY_BUFFER, 0);

    CUDA_SAFE_CALL(cudaGraphicsGLRegisterBuffer(
        &_positionResource, _positionBuffer, cudaGraphicsRegisterFlagsWriteDiscard));
    CUDA_SAFE_CALL(cudaGraphicsGLRegisterBuffer(
        &_colorResource, _colorBuffer, cudaGraphicsRegisterFlagsWriteDiscard));

    _program = createParticleProgram();
    _mvpUniform = glGetUniformLocation(_program, "modelViewProjection");
    _textureUniform = glGetUniformLocation(_program, "particleTexture");

    glGenVertexArrays(1, &_vertexArray);
    glBindVertexArray(_vertexArray);
    glBindBuffer(GL_ARRAY_BUFFER, _positionBuffer);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 3, sizeof(T) == sizeof(float) ? GL_FLOAT : GL_DOUBLE,
        GL_FALSE, 0, nullptr);
    glBindBuffer(GL_ARRAY_BUFFER, _colorBuffer);
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 4, GL_UNSIGNED_BYTE, GL_TRUE, 0, nullptr);
    glBindVertexArray(0);
    glBindBuffer(GL_ARRAY_BUFFER, 0);
}

void CudaGlParticleBuffers::update(const Particles& particles) {
    cudaGraphicsResource* resources[] = { _positionResource, _colorResource };
    CUDA_SAFE_CALL(cudaGraphicsMapResources(2, resources));

    void* mappedPositions = nullptr;
    void* mappedColors = nullptr;
    size_t positionBytes = 0;
    size_t colorBytes = 0;
    CUDA_SAFE_CALL(cudaGraphicsResourceGetMappedPointer(
        &mappedPositions, &positionBytes, _positionResource));
    CUDA_SAFE_CALL(cudaGraphicsResourceGetMappedPointer(
        &mappedColors, &colorBytes, _colorResource));

    const size_t requiredPositionBytes = _particleCount * sizeof(vector3T);
    const size_t requiredColorBytes = _particleCount * sizeof(unsigned int);
    if (positionBytes < requiredPositionBytes || colorBytes < requiredColorBytes) {
        std::cerr << "CUDA-OpenGL mapped buffer is smaller than the particle payload" << std::endl;
        std::exit(1);
    }

    CUDA_SAFE_CALL(cudaMemcpy(mappedPositions, particles.d_pos,
        requiredPositionBytes, cudaMemcpyDeviceToDevice));
    CUDA_SAFE_CALL(cudaMemcpy(mappedColors, particles.d_color,
        requiredColorBytes, cudaMemcpyDeviceToDevice));

    CUDA_SAFE_CALL(cudaGraphicsUnmapResources(2, resources));
}

void CudaGlParticleBuffers::draw(
    const GLuint particleTexture, const float* modelViewProjection) const {
    glUseProgram(_program);
    glUniformMatrix4fv(_mvpUniform, 1, GL_FALSE, modelViewProjection);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, particleTexture);
    glUniform1i(_textureUniform, 0);
    glBindVertexArray(_vertexArray);
    glDrawArrays(GL_POINTS, 0, static_cast<GLsizei>(_particleCount));
    glBindVertexArray(0);
    glUseProgram(0);
}

void CudaGlParticleBuffers::shutdown() {
    if (_positionResource) {
        CUDA_SAFE_CALL(cudaGraphicsUnregisterResource(_positionResource));
        _positionResource = nullptr;
    }
    if (_colorResource) {
        CUDA_SAFE_CALL(cudaGraphicsUnregisterResource(_colorResource));
        _colorResource = nullptr;
    }
    if (_positionBuffer) {
        glDeleteBuffers(1, &_positionBuffer);
        _positionBuffer = 0;
    }
    if (_colorBuffer) {
        glDeleteBuffers(1, &_colorBuffer);
        _colorBuffer = 0;
    }
    if (_vertexArray) {
        glDeleteVertexArrays(1, &_vertexArray);
        _vertexArray = 0;
    }
    if (_program) {
        glDeleteProgram(_program);
        _program = 0;
    }
    _mvpUniform = -1;
    _textureUniform = -1;
    _particleCount = 0;
}
