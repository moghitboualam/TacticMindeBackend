package com.tactimind.controller;

import com.tactimind.dto.PlayerDTO;
import com.tactimind.service.PlayerService;
import lombok.Data;
import lombok.RequiredArgsConstructor;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.*;

import java.util.List;

@RestController
@RequestMapping("/api/players")
@RequiredArgsConstructor
public class PlayerController {

    private final PlayerService playerService;

    @GetMapping
    public ResponseEntity<List<PlayerDTO>> getAllPlayers() {
        return ResponseEntity.ok(playerService.getAllPlayers());
    }

    @PutMapping("/{id}/lock")
    public ResponseEntity<PlayerDTO> toggleLock(@PathVariable Long id, @RequestBody LockRequest request) {
        return ResponseEntity.ok(playerService.updatePlayerLock(id, request.getLocked()));
    }

    @PutMapping("/{id}/position")
    public ResponseEntity<PlayerDTO> updatePosition(@PathVariable Long id, @RequestBody PositionRequest request) {
        return ResponseEntity.ok(playerService.updatePlayerPosition(id, request.getX(), request.getY()));
    }

    @PostMapping("/optimize")
    public ResponseEntity<List<PlayerDTO>> optimizeLineup() {
        return ResponseEntity.ok(playerService.optimizeLineup());
    }

    @GetMapping("/formations")
    public ResponseEntity<List<String>> getFormations() {
        return ResponseEntity.ok(playerService.getAvailableFormations());
    }

    @PostMapping("/formations/{name}/apply")
    public ResponseEntity<List<PlayerDTO>> applyFormation(@PathVariable String name) {
        return ResponseEntity.ok(playerService.applyFormation(name));
    }

    @Data
    static class LockRequest {
        private Boolean locked;
    }

    @Data
    static class PositionRequest {
        private Double x;
        private Double y;
    }
}
