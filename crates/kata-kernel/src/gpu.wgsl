fn linear(id:vec3u, size:vec3u)->u32 {
    return id.x+id.y*size.x*LANES;
}
