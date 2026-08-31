#pragma once

#include <GL/glew.h>

#include <cstddef>

class Particles;
struct cudaGraphicsResource;

class CudaGlParticleBuffers {
public:
    CudaGlParticleBuffers() = default;
    CudaGlParticleBuffers(const CudaGlParticleBuffers&) = delete;
    CudaGlParticleBuffers& operator=(const CudaGlParticleBuffers&) = delete;

    void initialize(size_t particleCount);
    void update(const Particles& particles);
    void draw(GLuint particleTexture, const float* modelViewProjection) const;
    void shutdown();

    GLuint positionBuffer() const { return _positionBuffer; }
    GLuint colorBuffer() const { return _colorBuffer; }

private:
    size_t _particleCount = 0;
    GLuint _positionBuffer = 0;
    GLuint _colorBuffer = 0;
    GLuint _vertexArray = 0;
    GLuint _program = 0;
    GLint _mvpUniform = -1;
    GLint _textureUniform = -1;
    cudaGraphicsResource* _positionResource = nullptr;
    cudaGraphicsResource* _colorResource = nullptr;
};
