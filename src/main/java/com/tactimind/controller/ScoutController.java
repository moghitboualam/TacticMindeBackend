package com.tactimind.controller;

import com.tactimind.dto.ScoutPlayerDTO;
import com.tactimind.service.ScoutService;
import lombok.Data;
import lombok.RequiredArgsConstructor;
import org.springframework.data.domain.Page;
import org.springframework.data.domain.Pageable;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.*;

import java.util.List;

@RestController
@RequestMapping("/api/scout")
@RequiredArgsConstructor
public class ScoutController {

    private final ScoutService scoutService;

    @GetMapping("/players")
    public ResponseEntity<Page<ScoutPlayerDTO>> searchPlayers(
            @RequestParam(required = false) String position,
            @RequestParam(required = false) Integer minRating,
            @RequestParam(required = false) Integer maxAge,
            @RequestParam(required = false) Boolean trending,
            Pageable pageable) {
        
        return ResponseEntity.ok(scoutService.searchPlayers(position, minRating, maxAge, trending, pageable));
    }

    @GetMapping("/players/{id}")
    public ResponseEntity<ScoutPlayerDTO> getPlayerById(@PathVariable Long id) {
        return ResponseEntity.ok(scoutService.getPlayerById(id));
    }

    @PostMapping("/players/compare")
    public ResponseEntity<List<ScoutPlayerDTO>> comparePlayers(@RequestBody CompareRequest request) {
        return ResponseEntity.ok(scoutService.comparePlayers(request.getPlayerIds()));
    }

    @Data
    static class CompareRequest {
        private List<Long> playerIds;
    }
}
